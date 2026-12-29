// Draws the clouds over the scene: enlarges the image of cloud_screen.wesl along the edges of whatever
// stands in front, and adds what needs every pixel, the stars and the moon.
// Drawn on an inward-facing sphere around the camera with the depth test disabled.
import super::cloud_field::CloudParams;
import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;
@if(DEPTH_PREPASS)
import bevy_pbr::prepass::utils::prepass_depth;

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> p: CloudParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var low_tex: texture_2d<f32>;

fn hash12(q: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(q.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Distance along the ray to what stands at pixel `px`, as cloud_screen.wesl saw it; 1e6 in the open.
fn reach_at(px: vec2<f32>) -> f32 {
@if(DEPTH_PREPASS) {
    let d = prepass_depth(vec4<f32>(px + vec2<f32>(0.5), 0.0, 1.0), 0u);
    if (d > 0.0) {
        return -depth_ndc_to_view_z(d);
    }
}
    return 1e6;
}

// Nine texels around the pixel, those at another distance left out.
fn clouds_at(frag: vec2<f32>) -> vec4<f32> {
    let k = max(p.screen.x, 1.0);
    let full = view.viewport.zw;
    let size = vec2<i32>(textureDimensions(low_tex));
    let here = reach_at(floor(frag));
    let q = (floor(frag) - vec2<f32>(floor(k * 0.5))) / k;
    let c = vec2<i32>(floor(q + vec2<f32>(0.5)));
    let f = q - vec2<f32>(c);
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    var best = vec4<f32>(0.0);
    var best_d = 1e9;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let id = clamp(c + vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1));
            let v = textureLoad(low_tex, id, 0);
            let there = reach_at(min(vec2<f32>(id) * k + vec2<f32>(floor(k * 0.5)), full - vec2<f32>(1.0)));
            // Clouds are far away: distances only matter as a ratio.
            let apart = abs(log2(there / here));
            let o = vec2<f32>(f32(x), f32(y)) - f;
            let w = exp(-dot(o, o) * 1.6);
            let near = apart + dot(o, o) * 0.05;
            if (near < best_d) {
                best_d = near;
                best = v;
            }
            let wd = w * exp(-apart * apart * 3.0);
            sum += v * wd;
            wsum += wd;
        }
    }
    return mix(best, sum / max(wsum, 1e-5), smoothstep(0.02, 0.12, wsum));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let cam = view.world_position;
    let dir = normalize(in.world_position.xyz - cam);
    // Star map coordinates and their pixel footprint (derivatives must be taken before any
    // data-dependent branch).
    let suv = dir.xz / (1.0 + max(dir.y, -0.5)) * 260.0;
    let star_px = max(length(dpdx(suv)), length(dpdy(suv)));
    var open_sky = true;
@if(DEPTH_PREPASS) {
    open_sky = prepass_depth(in.position, 0u) <= 0.0;
}
    let sun = p.sun_dir.xyz;
    let cl = clouds_at(in.position.xy);
    var col = cl.rgb;
    var trans = 1.0 - cl.a;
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
            col += sky_add * trans;
            trans *= 1.0 - sky_a;
        }
    }
    var alpha = 1.0 - trans;
    return vec4<f32>(col, alpha);
}
