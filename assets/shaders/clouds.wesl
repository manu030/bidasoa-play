// Volumetric clouds. The cloud near the camera is ray-marched here for every pixel; cloud beyond
// some seven kilometres comes from a panorama baked over many frames (cloud_bake.wesl). Both use
// the same density and lighting, cloud_field.wesl. This pass also draws the cirrus, the sun shafts
// under broken cloud, the glare around the sun, the stars and the moon.
// Drawn on an inward-facing sphere around the camera with depth test disabled; the march is
// limited by the opaque scene depth from the depth prepass.
import super::cloud_field::{place_of, behind_front, haze_colour, golden, CloudParams, P, SIGMA_CU, TAU, March, hg4pi, march_clouds, volume_light, pano_uv, PANO_SCALE};
import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;
@if(DEPTH_PREPASS)
import bevy_pbr::prepass::utils::prepass_depth;

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> p: CloudParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var noise_tex: texture_3d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var noise_smp: sampler;
// Optical paths to the sun and the sky around the camera (cloud_bake.wesl, `light`).
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var vol_tex: texture_3d<f32>;
// Panoramas of the distant cloud. Layer 0: premultiplied radiance and opacity; layer 1: x mean
// distance in km times opacity.
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var pano_a: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(5) var pano_b: texture_2d_array<f32>;

fn hash12(q: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(q.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn tame(c: vec4<f32>) -> vec4<f32> {
    let k = 1.0 / (1.0 + max(c.r, max(c.g, c.b)) * view.exposure / PANO_SCALE);
    return vec4<f32>(c.rgb * k, c.a);
}

// Cubic B-spline lookup in four bilinear taps: magnified texels never show. The colour is range
// compressed before filtering so that a burning rim keeps a smooth outline.
fn pano_smooth(tex: texture_2d_array<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(tex));
    let q = uv * size - vec2<f32>(0.5);
    let i = floor(q);
    let f = q - i;
    let g = vec2<f32>(1.0) - f;
    let w0 = g * g * g / 6.0;
    let w1 = vec2<f32>(2.0 / 3.0) - f * f * (vec2<f32>(1.0) - 0.5 * f);
    let w3 = f * f * f / 6.0;
    let w2 = vec2<f32>(1.0) - w0 - w1 - w3;
    let ga = w0 + w1;
    let gb = w2 + w3;
    let pa = (i + vec2<f32>(-0.5) + w1 / ga) / size;
    let pb = (i + vec2<f32>(1.5) + w3 / gb) / size;
    let c = (tame(textureSampleLevel(tex, noise_smp, pa, 0, 0.0)) * ga.x + tame(textureSampleLevel(tex, noise_smp, vec2<f32>(pb.x, pa.y), 0, 0.0)) * gb.x) * ga.y
        + (tame(textureSampleLevel(tex, noise_smp, vec2<f32>(pa.x, pb.y), 0, 0.0)) * ga.x + tame(textureSampleLevel(tex, noise_smp, pb, 0, 0.0)) * gb.x) * gb.y;
    let m = max(c.r, max(c.g, c.b));
    return vec4<f32>(c.rgb / (max(1.0 - m * view.exposure / PANO_SCALE, 0.004) * PANO_SCALE), c.a);
}

// Distant cloud in direction `dir` from the panorama baked around `centre`, moved to where the
// camera is now by its stored distance, and hidden by whatever opaque thing stands before it.
fn pano_lookup(tex: texture_2d_array<f32>, centre: vec4<f32>, cam: vec3<f32>, dir: vec3<f32>, tmax: f32) -> vec4<f32> {
    if (centre.w <= 0.0 || tmax < P.pano.x - P.pano.y) {
        return vec4<f32>(0.0);
    }
    let off = cam - centre.xyz;
    var dist = 22000.0;
    var uv = pano_uv(normalize(off + dir * dist));
    for (var i = 0; i < 2; i++) {
        let a = textureSampleLevel(tex, noise_smp, uv, 0, 0.0).a;
        let d = textureSampleLevel(tex, noise_smp, uv, 1, 0.0).x;
        dist = mix(dist, d * 1000.0 / max(a, 0.02), smoothstep(0.02, 0.10, a));
        uv = pano_uv(normalize(off + dir * dist));
    }
    var c = pano_smooth(tex, uv);
    c *= smoothstep(dist * 0.88, dist * 1.04, tmax);
    return c * centre.w;
}

// Cloud beyond the reach of the march, down to the horizon: seen that flat, a broken layer closes
// into a band. Two reads. Returns radiance and opacity.
fn far_deck(cam: vec3<f32>, dir: vec3<f32>) -> vec4<f32> {
    var o = vec4<f32>(0.0);
    for (var i = 0; i < i32(P.cfg.x); i++) {
        let L = P.layers[i];
        let place = place_of(L);
        if (place > 2) {
            continue;
        }
        let y = L.x + (L.y - L.x) * 0.2 - cam.y;
        if (y <= 0.0) {
            continue;
        }
        let t = y / max(dir.y, 1e-4);
        let a0 = smoothstep(0.62 * P.cfg.w, 0.95 * P.cfg.w, t);
        if (a0 <= 0.0) {
            continue;
        }
        // Banks along the horizon; beyond 160 km the layer is under it.
        let q = (cam.xz + P.origin.xz + dir.xz * min(t, 160000.0)) / 31000.0;
        let n = textureSampleLevel(noise_tex, noise_smp, vec3<f32>(q.x, 0.37, q.y), 0.0).b;
        let open = pow(1.0 - clamp(L.z + (n - 0.5) * 0.5, 0.0, 1.0), 3.0);
        let mu = dot(dir, P.sun_dir.xyz);
        let body = P.sun_lum.rgb * (0.3183 * 0.30 * clamp(P.sun_dir.y * 5.0 + 0.3, 0.0, 1.0)) + P.zenith.rgb * 0.6;
        let c = mix(body, haze_colour(mu), 1.0 - exp(-t / P.horizon.w));
        var a = a0 * (1.0 - open) * (1.0 - o.a);
        if (place > 0) {
            let s = behind_front(cam + dir * min(t, 160000.0)) - 550.0;
            a *= smoothstep(-500.0, 500.0, select(s, -s, place == 2));
        }
        o = vec4<f32>(o.rgb + c * a, o.a + a);
    }
    return vec4<f32>(o.rgb / max(o.a, 1e-4), o.a);
}

// Sunlight scattered by the air below broken cloud: bright shafts under the gaps. Uses the lowest slice of the
// light volume as a shadow map.
fn shafts(cam: vec3<f32>, dir: vec3<f32>, tmax: f32, jitter: f32) -> vec3<f32> {
    if (P.vol.w < 0.5 || P.pano.z <= 0.0) {
        return vec3<f32>(0.0);
    }
    // the most extensive layer of real cloud that is above the camera
    var li = -1;
    for (var i = 0; i < i32(P.cfg.x); i++) {
        if (place_of(P.layers[i]) < 3 && P.layers[i].x > max(cam.y, 60.0) && (li < 0 || P.layers[i].z > P.layers[li].z)) {
            li = i;
        }
    }
    if (li < 0) {
        return vec3<f32>(0.0);
    }
    let L = P.layers[li];
    let sun = P.sun_dir.xyz;
    var far = min(tmax, 11000.0);
    if (dir.y > 0.0) {
        far = min(far, (L.x - cam.y) / dir.y);
    }
    let n = 14;
    var acc = 0.0;
    var prev = 0.0;
    for (var i = 0; i < n; i++) {
        let e = pow((f32(i) + 1.0) / f32(n), 1.5);
        let t = far * mix(prev, e, jitter);
        var q = cam + dir * t;
        let air = exp(-max(q.y, 0.0) / 1400.0);
        q += sun * ((L.x - q.y) / max(sun.y, 0.05));
        q.y = L.x;
        let lp = volume_light(q, li, vol_tex, noise_smp);
        let vis = select(exp(-lp.x * SIGMA_CU * 0.30), 0.35, lp.x < 0.0);
        // Only the lit part is added: shade is what is left between the beams.
        acc += max(vis - 0.35, 0.0) * air * far * (e - prev) * exp(-t / P.horizon.w);
        prev = e;
    }
    let mu = dot(dir, sun);
    let phase = 0.75 * hg4pi(mu, 0.72) + 0.25;
    return P.sun_lum.rgb * (acc * phase * P.pano.z / (12.566 * P.horizon.w));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    P = p;
    let cam = view.world_position;
    let dir = normalize(in.world_position.xyz - cam);
    // Star map coordinates and their pixel footprint (derivatives must be taken before any
    // data-dependent branch).
    let suv = dir.xz / (1.0 + max(dir.y, -0.5)) * 260.0;
    let star_px = max(length(dpdx(suv)), length(dpdy(suv)));
    var tmax = p.cfg.w;
    var open_sky = true;
@if(DEPTH_PREPASS) {
    let d = prepass_depth(in.position, 0u);
    if (d > 0.0) {
        open_sky = false;
        let fwd = -normalize(view.world_from_view[2].xyz);
        let vz = -depth_ndc_to_view_z(d);
        tmax = min(tmax, vz / max(dot(dir, fwd), 0.05));
    }
}
    // The sea is not in the depth prepass. It is drawn before the clouds, so the march only has to
    // stop at its surface.
    if (dir.y < -1e-4 && cam.y > 0.0) {
        tmax = min(tmax, -cam.y / dir.y);
    }
    // Interleaved gradient noise: an ordered-dither-like pattern that FXAA/TAA smooth well.
    // With temporal anti-aliasing it also moves every frame, and the history averages it away.
    let ign = fract(52.9829189 * fract(dot(in.position.xy, vec2<f32>(0.06711056, 0.00583715))));
    let jitter = fract(ign + p.zenith.w * 0.61803399 * f32(view.frame_count % 64u));
    let sun = p.sun_dir.xyz;
    let cos_t = dot(dir, sun);
    // Without temporal averaging a narrow jitter leaves less grain; the fine steps hide the rest.
    let jm = 0.5 + (jitter - 0.5) * mix(0.55, 1.0, p.zenith.w);
    // Near cloud, up to where the panoramas take over entirely.
    var tn = tmax;
    if (p.pano_a.w + p.pano_b.w > 0.999) {
        var ra = 0.0;
        if (p.pano_a.w > 0.0) { ra = distance(cam, p.pano_a.xyz); }
        if (p.pano_b.w > 0.0) { ra = max(ra, distance(cam, p.pano_b.xyz)); }
        tn = min(tn, p.pano.x + ra);
    }
    let m = march_clouds(cam, dir, 0.0, tn, tmax, jm, 1, 5, i32(p.cfg.y), noise_tex, noise_smp, vol_tex);
    var trans = m.trans;
    var col = m.col;
    if (trans > 0.012) {
        let far = pano_lookup(pano_a, p.pano_a, cam, dir, tmax) + pano_lookup(pano_b, p.pano_b, cam, dir, tmax);
        col += far.rgb * trans;
        trans *= 1.0 - far.a;
    } else {
        trans = 0.0;
    }
    // A little below the level too: there the ground may end before the horizon does.
    if (open_sky && dir.y > -0.004 && trans > 0.012) {
        let f = far_deck(cam, dir);
        col += f.rgb * (f.a * trans);
        trans *= 1.0 - f.a;
        // The glowing band of a low sun along the horizon, strongest below the sun itself.
        let az = max(dot(normalize(dir.xz), normalize(sun.xz + vec2<f32>(1e-5))), 0.0);
        let v = golden() * exp(-max(dir.y, 0.0) * 7.0) * (0.22 + 0.38 * az * az);
        let glow = P.horizon.rgb * vec3<f32>(1.35, 0.80, 0.40) * (0.75 + 0.9 * az * az * az);
        col += glow * (v * trans);
        trans *= 1.0 - v;
    }
    // Glare of a low sun in hazy air, hidden by cloud in front of it.
    if (open_sky && cos_t > 0.0) {
        let low = 1.0 - smoothstep(0.08, 0.5, sun.y);
        let g = pow(cos_t, 420.0) * 0.050 + pow(cos_t, 36.0) * 0.0045 * low;
        col += p.sun_lum.rgb * (g * trans * smoothstep(-0.03, 0.02, sun.y));
    }
    col += shafts(cam, dir, tmax, jitter);
    // High cirrus: a thin sheet of ice streaks far above the weather, seen only against open sky.
    let cirrus = p.sun_dir.w;
    if (cirrus > 0.01 && open_sky && dir.y > 0.015 && cam.y < 9000.0 && trans > 0.05) {
        let tc = (9500.0 - cam.y) / dir.y;
        let pc = cam.xz + dir.xz * tc + p.origin.xz * 0.6;
        // Streaks run along the jet, here roughly WSW-ENE.
        let u = vec2<f32>(pc.x * 0.94 - pc.y * 0.34, pc.x * 0.34 + pc.y * 0.94);
        let big = textureSampleLevel(noise_tex, noise_smp, vec3<f32>(pc / 140000.0, 0.13), 0.0).b;
        let w2 = textureSampleLevel(noise_tex, noise_smp, vec3<f32>(pc / 47000.0, 0.71), 0.0).rg - vec2<f32>(0.5);
        let n1 = textureSampleLevel(noise_tex, noise_smp, vec3<f32>(u.x / 52000.0 + w2.x * 0.25, u.y / 11000.0 + w2.y * 0.6, 0.31), 0.0).r;
        let n2 = textureSampleLevel(noise_tex, noise_smp, vec3<f32>(u.x / 14000.0, u.y / 3300.0 + w2.x * 0.8, 0.77), 0.0).g;
        let f = n1 * 0.62 + n2 * 0.38 + (big - 0.5) * 0.7;
        let a_c = smoothstep(0.50, 1.0, f) * cirrus * smoothstep(0.015, 0.12, dir.y) * exp(-tc / 160000.0);
        if (a_c > 0.002) {
            let g = 0.62;
            let hg = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_t, 1.5);
            // Cirrus is still in full sun after it has set at the ground.
            let sun_hi = p.sun_lum.rgb * (0.3183 * clamp(sun.y * 4.0 + 0.55, 0.0, 1.0));
            var c = sun_hi * (0.30 + 0.22 * hg) + p.zenith.rgb * 0.55;
            c = mix(c, p.horizon.rgb, 1.0 - exp(-tc / max(p.horizon.w * 4.0, 60000.0)));
            col += c * (a_c * trans);
            trans *= 1.0 - a_c;
        }
    }
    // Night sky behind everything: stars and the moon. Output-referred, so they do not depend
    // on the night exposure.
    let zl = dot(p.zenith.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let dark = 1.0 - smoothstep(0.02, 1.5, zl);
    if (open_sky && dir.y > 0.0 && trans > 0.05) {
        let haze_k = smoothstep(0.01, 0.22, dir.y);
        var sky_add = vec3<f32>(0.0);
        var sky_a = 0.0;
        if (dark > 0.01) {
            // Stereographic map of the upper hemisphere, about a quarter of a degree per cell.
            let id = floor(suv);
            let h = hash12(id + vec2<f32>(17.0, 59.0));
            if (h > 0.985) {
                let c = id + vec2<f32>(0.25) + 0.5 * vec2<f32>(hash12(id + vec2<f32>(3.0, 91.0)), hash12(id + vec2<f32>(71.0, 13.0)));
                let r0 = 0.06;
                let r = max(r0, star_px * 0.75);
                let dd = suv - c;
                // Few bright stars, many faint ones.
                let mag = pow((h - 0.985) * 66.7, 4.0) * 1.6 + 0.07 + 0.10 * hash12(id + vec2<f32>(7.0, 77.0));
                let s_i = exp(-dot(dd, dd) / (r * r)) * min((r0 * r0) / (r * r) * 14.0, 1.0) * mag;
                let tint = mix(vec3<f32>(1.0, 0.86, 0.72), vec3<f32>(0.78, 0.86, 1.0), hash12(id + vec2<f32>(29.0, 43.0)));
                sky_add += tint * s_i * dark * haze_k;
                sky_a = max(sky_a, clamp(s_i * dark * haze_k, 0.0, 1.0));
            }
        }
        let m = p.moon.xyz;
        if (m.y > -0.02 && p.moon.w > 0.02) {
            let cm = dot(dir, m);
            let rad = 0.0075;
            if (cm > cos(rad * 6.0)) {
                let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), m));
                let up = cross(m, right);
                let q = vec2<f32>(dot(dir, right), dot(dir, up)) / rad;
                let r2 = dot(q, q);
                let disc = 1.0 - smoothstep(0.85, 1.0, r2);
                let nrm = right * q.x + up * q.y - m * sqrt(max(1.0 - r2, 0.0));
                let lit = smoothstep(-0.08, 0.18, dot(nrm, sun)) * (0.72 + 0.28 * sqrt(max(1.0 - r2, 0.0)));
                // Maria: a little large-scale mottling.
                let mare = 0.80 + 0.20 * hash12(floor(q * 3.0) + vec2<f32>(5.0, 9.0));
                let bright = mix(0.35, 1.0, dark);
                let glow = exp(-max(r2 - 1.0, 0.0) * 0.35) * 0.10 * p.moon.w * dark;
                let mc = vec3<f32>(1.0, 0.97, 0.90) * (disc * (lit * mare * 0.95 + 0.012) * bright + glow);
                sky_add += mc * haze_k;
                sky_a = max(sky_a, clamp(max(disc * lit, glow) * haze_k, 0.0, 1.0));
            }
        }
        if (sky_a > 0.002) {
            col += sky_add / max(view.exposure, 1e-9) * trans;
            trans *= 1.0 - sky_a;
        }
    }
    var alpha = 1.0 - trans;
    return vec4<f32>(col * view.exposure, alpha);
}
