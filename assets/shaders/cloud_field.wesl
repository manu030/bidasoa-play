// The cloud field and its lighting, shared by the per-pixel march (clouds.wesl), the amortised
// panorama of distant cloud and the sun-shadow volume (cloud_bake.wesl). One definition of the
// density keeps the three in step.
//
// Conventions: positions are render-space metres (x east, y up, z south). `P.origin` turns them
// into the tiling "cloud space" that drifts with the wind.

struct CloudParams {
    // base m, top m, coverage 0..1, kind (0 cumulus .. 1 stratus) + 2 * place, see `place_of`
    layers: array<vec4<f32>, 4>,
    // x layer count, y march step budget, z fine step as a fraction of the distance, w max distance m
    cfg: vec4<f32>,
    // x,z: world offset of the render origin plus wind drift; w: time s
    origin: vec4<f32>,
    // xyz to the sun, w amount of high cirrus
    sun_dir: vec4<f32>,
    // rgb sun illuminance on the cloud (lux), w share of it that reaches the ground
    sun_lum: vec4<f32>,
    // rgb zenith luminance, w 1 when temporal anti-aliasing is on
    zenith: vec4<f32>,
    // rgb horizon luminance, w fog distance m
    horizon: vec4<f32>,
    // xyz direction to the moon, w illuminated fraction
    moon: vec4<f32>,
    // sun-shadow volume: x,z render-space min corner, y extent m, w 1 when it holds data
    vol: vec4<f32>,
    // centres of the two panoramas in render space; w: weight in the crossfade (0 = unused)
    pano_a: vec4<f32>,
    pano_b: vec4<f32>,
    // x radius beyond which cloud comes from the panorama, y width of the blend, z shaft strength,
    // w render x of grid east 0 (anchors the lens clouds)
    pano: vec4<f32>,
    // Phenomena that belong to a place, see `CloudParams` in weather_fx.rs.
    front: vec4<f32>,
    front_l: vec4<f32>,
    valley: array<vec4<f32>, 3>,
    valley_l: vec4<f32>,
    foehn: vec4<f32>,
    foehn_wall: vec4<f32>,
    // x: pixels of the image per texel of cloud_screen.wesl, both ways
    screen: vec4<f32>,
}

// Set once at the top of every entry point.
var<private> P: CloudParams;

const VOL_SLICES: f32 = 16.0;
const TAU: f32 = 6.28318530718;
// Extinction of dense cumulus and of a stratiform deck, 1/m.
const SIGMA_CU: f32 = 0.030;
const SIGMA_ST: f32 = 0.006;

// Where a layer exists. 0 everywhere, 1 only behind the front line, 2 only ahead of it, 3 the roll
// cloud of the front, 4 the lens clouds of the lee waves, 5 the foehn wall, 6 the valley fog.
// A layer of kind 4 to 6 stands still over the ground and meets the terrain: it is always marched
// per pixel and never goes to the panorama.
fn place_of(L: vec4<f32>) -> i32 {
    return i32(L.w * 0.5);
}

fn kind_of(L: vec4<f32>) -> f32 {
    return L.w - 2.0 * floor(L.w * 0.5);
}

fn hg4pi(mu: f32, g: f32) -> f32 {
    return (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5);
}

// 1 in the golden hour: the sun between the horizon and some twenty degrees, not under a deck.
fn golden() -> f32 {
    let y = P.sun_dir.y;
    return smoothstep(-0.02, 0.05, y) * (1.0 - smoothstep(0.24, 0.42, y)) * smoothstep(0.15, 0.7, P.sun_lum.w);
}

fn cell_size(thick: f32, kind: f32) -> f32 {
    return mix(clamp(thick * 6.0, 6500.0, 12000.0), 9000.0, kind);
}

// Unclamped base density: > 0 inside the cloud, growing about 1 per 60 m inwards; the negative
// side says how far outside the cloud the point is. Three texture reads.
// Mirrored (at one height) by cloud_shadow() in surface.wesl and water.wesl.
fn base_density(pos: vec3<f32>, L: vec4<f32>, noise: texture_3d<f32>, smp: sampler) -> f32 {
    let place = place_of(L);
    if (place == 0) {
        return plain_density(pos, L, noise, smp);
    }
    return placed_density(pos, L, place, noise, smp);
}

// Metres behind the front line (negative ahead of it).
fn behind_front(pos: vec3<f32>) -> f32 {
    return P.front.z - dot(pos.xz, P.front.xy);
}

// Distance from the axis of the valley, m.
fn valley_distance(q: vec2<f32>) -> f32 {
    var d2 = 1e12;
    var a = P.valley[0].xy;
    for (var i = 1; i < 6; i++) {
        let v = P.valley[i / 2];
        let b = select(v.xy, v.zw, i % 2 == 1);
        let ab = b - a;
        let r = q - a - ab * clamp(dot(q - a, ab) / max(dot(ab, ab), 1.0), 0.0, 1.0);
        d2 = min(d2, dot(r, r));
        a = b;
    }
    return sqrt(d2);
}

// The clouds that belong to a place. Everything outside their own area returns before any read.
fn placed_density(pos: vec3<f32>, L: vec4<f32>, place: i32, noise: texture_3d<f32>, smp: sampler) -> f32 {
    if (pos.y < L.x || pos.y > L.y) {
        return -4.0;
    }
    let wp = vec3<f32>(pos.x + P.origin.x, pos.y, pos.z + P.origin.z);
    if (place <= 2) {
        // A normal layer cut by the front line. The edge is ragged, waves along the line and leans
        // back with height, so that it reads as a rising bank and not as a wall.
        let up = max(pos.y - P.front_l.x, 0.0);
        let far_s = behind_front(pos) - 550.0;
        if (abs(far_s - 0.7 * up) > 3500.0 + up) {
            if ((far_s > 0.0) == (place == 1)) {
                return plain_density(pos, L, noise, smp);
            }
            return -4.0;
        }
        let wave = textureSampleLevel(noise, smp, vec3<f32>(wp.x, 9000.0, wp.z) / 23000.0, 0.0).b;
        var s = far_s - 0.7 * up + (wave - 0.5) * 0.9 * min(up, 2500.0);
        s = select(s, -s, place == 2);
        if (s < -900.0) {
            return -4.0;
        }
        let d = plain_density(pos, L, noise, smp);
        if (s > 1200.0) {
            return d;
        }
        let e = textureSampleLevel(noise, smp, wp / 4100.0, 0.0).r;
        return min(d, (s + (e - 0.5) * 700.0) / 90.0);
    }
    if (place == 3) {
        // Roll cloud: a long cylinder that leans forward over the line, wavering along it.
        let s0 = behind_front(pos);
        if (s0 < -700.0 || s0 > 2300.0) {
            return -4.0;
        }
        let along = dot(pos.xz, vec2<f32>(-P.front.y, P.front.x));
        let n = textureSampleLevel(noise, smp, vec3<f32>(along / 26000.0, 0.21, s0 / 40000.0), 0.0).b;
        let r = textureSampleLevel(noise, smp, vec3<f32>(wp.x, wp.y * 1.6, wp.z) / 5200.0, 0.0).r;
        let half_h = (L.y - L.x) * 0.5;
        let y = (pos.y - L.x) / half_h - 1.0;
        let s = (s0 - 760.0 - (n - 0.5) * 900.0 + y * 260.0) / 720.0;
        let e = length(vec2<f32>(s, y * (1.12 - 0.3 * (n - 0.5))));
        return (1.0 - e) * 7.0 + (r - 0.5) * 3.0;
    }
    if (place == 4) {
        // Lens clouds: piles of smooth plates, flat below, on the crests of the lee waves.
        let step_z = max(P.foehn.w, 1000.0);
        let k = clamp(round((P.foehn.y - pos.z) / step_z), 0.0, 3.0);
        let dz = pos.z - (P.foehn.y - k * step_z);
        let x = pos.x - P.pano.w - k * 6100.0;
        let ix = round(x / 17000.0);
        let dx = x - ix * 17000.0;
        let vary = fract(sin(ix * 12.99 + k * 78.23) * 43.758);
        let size = (0.55 + 0.45 * P.foehn.x) * (0.70 + 0.45 * vary) * (1.0 - 0.13 * k);
        if (abs(dz) > 2600.0 * size || abs(dx) > 6200.0 * size) {
            return -4.0;
        }
        let half_h = (L.y - L.x) * 0.5;
        var y = (pos.y - L.x) / half_h - 1.0 + 0.35;
        // the crest line bows downwind towards its ends
        let q = vec2<f32>(dx / 5600.0, (dz + dx * dx / 16000.0 * 0.55) / 1900.0) / size;
        let plates = 0.17 * sin(y * 12.0 + vary * 6.0) * smoothstep(0.15, 0.8, sqrt(dot(q, q)));
        y = select(y / 1.15, y / 0.50, y < 0.0) / (0.75 + 0.25 * size);
        return (1.0 + plates - sqrt(dot(q, q) + y * y)) * 2.4;
    }
    if (place == 5) {
        // Foehn wall: a bank over the ridges that spills over them and dries out going down.
        let s = pos.z - P.foehn_wall.w;
        if (s < -900.0 || s > 26000.0) {
            return -4.0;
        }
        let n = textureSampleLevel(noise, smp, vec3<f32>(wp.x, pos.y * 2.0, wp.z) / 5200.0, 0.0).r;
        let b = textureSampleLevel(noise, smp, vec3<f32>(wp.x, pos.y, wp.z) / 14000.0, 0.0).b;
        let top = L.x + (L.y - L.x) * (0.30 + 0.62 * smoothstep(-300.0, 1700.0, s)) * (0.72 + 0.42 * b);
        var d = min((top - pos.y) / 55.0, (s + (n - 0.5) * 1300.0 + 200.0) / 160.0);
        d = min(d, (pos.y - L.x - 160.0 * b) / 60.0 + n - 0.5);
        return min(d, (n * 0.6 + b * 0.4 - 0.62 + 0.55 * L.z) / 0.10);
    }
    // Valley fog: a bank with a gently rolling top that thins out on both sides of the river.
    let dist = valley_distance(pos.xz);
    if (dist > P.valley_l.w) {
        return -4.0;
    }
    let n = textureSampleLevel(noise, smp, vec3<f32>(wp.x, pos.y * 2.0, wp.z) / 3300.0, 0.0).r;
    let side = 1.0 - smoothstep(P.valley_l.z * 0.6, P.valley_l.w, dist);
    let top = P.valley_l.x * (0.45 + 0.35 * side + 0.32 * n);
    return min((top - pos.y) / 32.0, (P.valley_l.w - 260.0 - dist + (n - 0.5) * 500.0) / 260.0);
}

fn plain_density(pos: vec3<f32>, L: vec4<f32>, noise: texture_3d<f32>, smp: sampler) -> f32 {
    let thick = L.y - L.x;
    let h = (pos.y - L.x) / thick;
    if (h <= -0.02 || h >= 1.0) {
        return -4.0;
    }
    let kind = kind_of(L);
    let w = vec3<f32>(pos.x + P.origin.x, pos.y, pos.z + P.origin.z);
    let cell = cell_size(thick, kind);
    let q = vec3<f32>(w.x, w.y * mix(1.0, 3.0, kind), w.z) / cell;
    // Large-scale variation of the coverage: open lanes and dense banks some ten kilometres across.
    let bigs = textureSampleLevel(noise, smp, vec3<f32>(w.x, 0.0, w.z) / 31000.0 + vec3<f32>(0.0, 0.37, 0.0), 0.0);
    // The volume tiles every `cell` metres; warping it by the large field and mixing a rotated
    // lookup at an incommensurate scale breaks up the lattice.
    let warp = (bigs.rg - vec2<f32>(0.5)) * 0.9;
    let s1 = textureSampleLevel(noise, smp, q + vec3<f32>(warp.x, 0.0, warp.y), 0.0).r;
    let r2 = vec2<f32>(0.788 * w.x - 0.616 * w.z, 0.616 * w.x + 0.788 * w.z) / (cell * 1.873);
    let s2 = textureSampleLevel(noise, smp, vec3<f32>(r2.x + 0.37, q.y * 0.61 + 0.21, r2.y + 0.59) - vec3<f32>(warp.y, 0.0, warp.x) * 0.5, 0.0).r;
    let n = clamp(0.5 + ((s1 * 0.60 + s2 * 0.40) - 0.5) * 1.30, 0.0, 1.0);

    // Cumulus. Where the local coverage is deep the towers climb to the top of the layer; small
    // clouds stay shallow. The base is level but hangs unevenly.
    let cov = L.z;
    let c = clamp(cov * 0.78 + (bigs.b - 0.5) * 2.0 * min(cov, 1.0 - cov) * 1.5, 0.0, 1.0);
    let hb = h - (s2 - 0.5) * 0.16;
    let deep = clamp((n - (1.0 - c)) / 0.30, 0.0, 1.0);
    let top = mix(0.34, 0.98, smoothstep(0.05, 0.85, deep) * smoothstep(0.12, 0.50, c));
    let x = clamp(hb / top, 0.0, 1.0);
    let dome = sqrt(max(1.0 - x * x * x, 0.0));
    let cu_c = c * (0.55 + 0.45 * dome) * smoothstep(-0.01, 0.05, hb);
    var cu = (n - (1.0 - cu_c)) / 0.10;
    cu = min(cu, (top - hb) * thick / 60.0);
    // Stratus: an even deck whose thickness undulates, read from below as lighter and darker bands.
    let strat = smoothstep(0.0, 0.25, h) * smoothstep(1.0, 0.65, h);
    let ns = n * 0.80 + bigs.b * 0.20;
    var st = (ns + (strat - 1.0) * 0.35 - (1.0 - cov) * 0.75) / 0.22;
    st *= 0.22 + 0.78 * smoothstep(0.25, 0.75, s2 * 0.55 + s1 * 0.25 + bigs.b * 0.20);
    return mix(cu, st, kind);
}

// Billows eaten out of (and swelling from) the base density at about 300-150, 90-45 and 28-14 m.
// `lod` is the size in metres below which detail would only alias. Up to three reads.
fn erode(d: f32, pos: vec3<f32>, L: vec4<f32>, lod: f32, noise: texture_3d<f32>, smp: sampler) -> f32 {
    if (d <= -1.6 || d > 6.0) {
        return d;
    }
    let place = place_of(L);
    if (place == 4) {
        return d; // lens clouds are smooth
    }
    // the fog bank is soft, whatever its density
    let kind = select(kind_of(L), 1.0, place == 6);
    let h = clamp((pos.y - L.x) / (L.y - L.x), 0.0, 1.0);
    let w = vec3<f32>(pos.x + P.origin.x, pos.y, pos.z + P.origin.z);
    // The tops boil: the billows climb slowly through the cloud.
    let rise = vec3<f32>(0.0, P.origin.w, 0.0);
    // Turrets above, a soft and ragged base below.
    let k = mix(1.0, mix(0.85, 1.0, smoothstep(0.03, 0.30, h)), 1.0 - kind) * mix(1.0, 0.30, kind);
    let e1 = textureSampleLevel(noise, smp, (w - rise * 1.1) / 1900.0, 0.0).g;
    // Billows swell from the body of the cloud; they must not leave crumbs floating around it.
    var b1 = 0.62 - smoothstep(0.24, 0.80, e1);
    b1 = select(b1, b1 * smoothstep(-1.3, 0.3, d), b1 < 0.0);
    var r = d - k * b1 * 4.2 * (1.0 - smoothstep(150.0, 600.0, lod));
    let f2 = 1.0 - smoothstep(35.0, 110.0, lod);
    if (f2 > 0.0 && r > -1.4 && r < 3.0) {
        let e2 = textureSampleLevel(noise, smp, (w - rise * 0.6) / 560.0 + vec3<f32>(0.31, 0.17, 0.53), 0.0).g;
        r -= k * (0.60 - smoothstep(0.24, 0.80, e2)) * 2.1 * f2;
        let f3 = 1.0 - smoothstep(12.0, 42.0, lod);
        if (f3 > 0.0 && r > -0.7 && r < 1.5) {
            let e3 = textureSampleLevel(noise, smp, w / 170.0 + vec3<f32>(0.71, 0.43, 0.11), 0.0).g;
            r -= k * (0.58 - e3) * 2.0 * f3;
        }
    }
    return r;
}

// Optical path to the sun and to the open sky from `pos`, in metres of dense cloud, through every
// layer. `n` samples towards the sun (three reads each per layer).
fn march_light(pos: vec3<f32>, n: i32, up_n: i32, noise: texture_3d<f32>, smp: sampler) -> vec2<f32> {
    let nl = i32(P.cfg.x);
    var sun_m = 0.0;
    var up_m = 0.0;
    let s = P.sun_dir.xyz;
    for (var k = 0; k < nl; k++) {
        let L = P.layers[k];
        if (pos.y >= L.y) {
            continue;
        }
        let rel = mix(1.0, SIGMA_ST / SIGMA_CU, kind_of(L));
        // Towards the sun: from the point (or the base above it) to the top of the layer, at most
        // twelve kilometres when the sun is low, in steps that grow.
        let sy = max(s.y, 0.03);
        let t0 = max((L.x - pos.y) / sy, 0.0);
        let t1 = min((L.y - pos.y) / sy, t0 + 12000.0);
        let span = t1 - t0;
        var prev = 0.0;
        for (var i = 1; i <= n; i++) {
            let f = f32(i) / f32(n);
            let e = f * f;
            let t = t0 + span * 0.5 * (prev + e);
            sun_m += clamp(base_density(pos + s * t, L, noise, smp) - 0.15, 0.0, 1.0) * span * (e - prev) * rel;
            prev = e;
        }
        let y0 = max(L.x, pos.y);
        for (var i = 0; i < up_n; i++) {
            let y = mix(y0, L.y, (f32(i) + 0.5) / f32(up_n));
            up_m += clamp(base_density(vec3<f32>(pos.x, y, pos.z), L, noise, smp) - 0.15, 0.0, 1.0) * (L.y - y0) / f32(up_n) * rel;
        }
    }
    return vec2<f32>(sun_m, up_m);
}

// The same from the precomputed volume; x < 0 when the point is outside it. One read.
fn volume_light(pos: vec3<f32>, li: i32, vol: texture_3d<f32>, smp: sampler) -> vec2<f32> {
    let u = (pos.xz - P.vol.xy) / P.vol.z;
    if (P.vol.w < 0.5 || any(u < vec2<f32>(0.01)) || any(u > vec2<f32>(0.99))) {
        return vec2<f32>(-1.0);
    }
    let L = P.layers[li];
    let h = clamp((pos.y - L.x) / (L.y - L.x), 0.0, 1.0);
    // Slices of the four layers are stacked; stay inside this layer's own.
    let z = (f32(li) * VOL_SLICES + 0.5 + h * (VOL_SLICES - 1.0)) / (4.0 * VOL_SLICES);
    let v = textureSampleLevel(vol, smp, vec3<f32>(u, z), 0.0).rg;
    return v * v;
}

// Radiance scattered towards the viewer per unit of opacity. `lp` = optical paths in metres of
// dense cloud, `near_od` optical depth of the billow just in front, `mu` cosine to the sun, `soft`
// 1 where one sample stands for a stretch of cloud too long to show a single burning edge.
fn cloud_radiance(pos: vec3<f32>, L: vec4<f32>, lp: vec2<f32>, near_od: f32, mu: f32, soft: f32) -> vec3<f32> {
    let sun = P.sun_dir.xyz;
    let gold = golden();
    let sun_e = P.sun_lum.rgb * mix(vec3<f32>(1.0), vec3<f32>(1.18, 0.86, 0.50), gold) * (0.3183 * clamp(sun.y * 5.0 + 0.3, 0.0, 1.0));
    let od = lp.x * SIGMA_CU * 0.62 + near_od;
    // Octaves of multiple scattering: every order sees a thinner medium and a rounder phase
    // function. The first gives the burning rims against the light, the last the glow of the core.
    var scat = exp(-od) * (0.42 * hg4pi(mu, mix(0.80, 0.50, soft)) + 0.58 * hg4pi(mu, -0.12)) * 0.62;
    scat += 0.50 * exp(-od * 0.32) * mix(1.0, hg4pi(mu, 0.45), 0.55);
    scat += 0.20 * exp(-od * 0.13);
    // Light that has diffused right through: falls slowly with depth, so that a base is bright where
    // the cloud above it is thin and dark under the towers.
    scat += 0.55 * (1.0 - 0.45 * gold) / (1.0 + 0.30 * lp.x * SIGMA_CU + 0.2 * near_od);
    scat *= mix(1.12 + 0.30 * smoothstep(0.25, 0.70, sun.y), 0.55, kind_of(L));
    let h = clamp((pos.y - L.x) / (L.y - L.x), 0.0, 1.0);
    // Skylight from above through the cloud, from the sides, and bounced off ground and sea.
    let up = exp(-lp.y * SIGMA_CU * 0.10);
    let crease = exp(-near_od * 0.55);
    // In the golden hour the shaded side takes the violet of the twilight arch.
    let sky = (P.zenith.rgb * (0.22 + 0.62 * up) + P.horizon.rgb * (0.10 + 0.08 * h) * (1.0 - 0.5 * gold)) * mix(vec3<f32>(1.0), vec3<f32>(1.18, 1.03, 1.30), gold);
    let ground = (P.sun_lum.rgb * (0.3183 * max(sun.y, 0.0) * P.sun_lum.w) + (P.zenith.rgb + P.horizon.rgb) * 0.25) * vec3<f32>(0.11, 0.13, 0.12);
    // The roll cloud of a squall is full of water and stands under its own deck.
    var dim = 1.0;
    let place = place_of(L);
    if (place == 3) {
        dim = 0.42;
    } else if (place == 1) {
        dim = 1.0 - 0.45 * (1.0 - smoothstep(1500.0, 9000.0, behind_front(pos))) * (1.0 - smoothstep(0.1, 0.7, (pos.y - L.x) / (L.y - L.x)));
    }
    return (sun_e * scat + (sky + ground * (1.0 - h) * 1.1) * mix(0.55, 1.0, crease)) * dim;
}

// Haze between the viewer and the cloud, warm and bright towards a low sun.
fn haze_colour(mu: f32) -> vec3<f32> {
    let low = 1.0 - smoothstep(0.05, 0.45, P.sun_dir.y);
    let g = pow(max(mu, 0.0), 6.0);
    return P.horizon.rgb * mix(vec3<f32>(1.0), vec3<f32>(1.12, 0.80, 0.52), golden()) * (1.0 + (0.5 + 1.1 * low) * g) + P.sun_lum.rgb * (0.022 * low * g);
}

// Share of the cloud at `pos` that the per-pixel march draws; the panorama holds the rest.
fn near_share(pos: vec3<f32>) -> f32 {
    let wa = P.pano_a.w;
    let wb = P.pano_b.w;
    var far = 0.0;
    if (wa > 0.0) {
        far += wa * smoothstep(P.pano.x - P.pano.y, P.pano.x, distance(pos, P.pano_a.xyz));
    }
    if (wb > 0.0) {
        far += wb * smoothstep(P.pano.x - P.pano.y, P.pano.x, distance(pos, P.pano_b.xyz));
    }
    return 1.0 - far;
}

struct March {
    col: vec3<f32>,
    trans: f32,
    // opacity-weighted distance and its weight
    dist: f32,
    wsum: f32,
}

// Marches one layer between t0 and t1. Long strides through clear air with the base density only;
// where a cloud comes near, the march backs up one stride and goes on in fine steps with all the
// detail. `share`: 0 = everything, 1 = what near_share() leaves to the pixel, 2 = the rest. `ln`: sun samples when the light
// volume does not cover the point.
fn march_layer(st: March, cam: vec3<f32>, dir: vec3<f32>, li: i32, t0: f32, t1: f32, jitter: f32, share: i32, ln: i32, steps: i32,
        noise: texture_3d<f32>, smp: sampler, vol: texture_3d<f32>) -> March {
    var o = st;
    let L = P.layers[li];
    let mu = dot(dir, P.sun_dir.xyz);
    let thick = L.y - L.x;
    let kind = kind_of(L);
    let sigma = mix(SIGMA_CU, SIGMA_ST, kind);
    let fine_k = P.cfg.z;
    let fine_min = mix(9.0, 40.0, kind);
    let coarse_min = clamp(thick * 0.09, 60.0, 160.0);
    // Keep the whole range within the step budget on long grazing rays.
    let a0 = max(t0, coarse_min / 0.02);
    let grow = max(0.02, log(max(t1 / a0, 1.0)) / (0.55 * f32(steps)));
    var ts = t0;
    var fine = false;
    var clear_n = 0;
    var last_coarse = 0.0;
    // Light found by the direct march, and where. It changes over hundreds of metres, much more
    // slowly than the samples follow each other: a solid deck would otherwise pay for it every time.
    var lit = vec2<f32>(0.0);
    var lit_t = -1e9;
    for (var i = 0; i < steps; i++) {
        if (ts >= t1 || o.trans < 0.012) {
            break;
        }
        let coarse_dt = max(coarse_min, ts * grow);
        if (!fine) {
            let dt = min(coarse_dt, t1 - ts);
            let d = base_density(cam + dir * (ts + dt * jitter), L, noise, smp);
            if (d > -1.7) {
                fine = true;
                clear_n = 0;
                // Back to where the previous stride was known to be clear.
                ts = max(ts + dt * jitter - dt, max(ts - last_coarse * (1.0 - jitter), t0));
                last_coarse = 0.0;
                continue;
            }
            last_coarse = dt;
            ts += dt;
            continue;
        }
        // Inside long banks the stride grows just enough for the budget to last to the far end.
        let r = max(ts, 300.0);
        let need = 0.65 * r * (pow(max(t1 / r, 1.0), 1.0 / f32(steps - i)) - 1.0);
        let dt = min(max(min(max(fine_min, ts * fine_k), coarse_dt * 0.6), need), t1 - ts);
        let t = ts + dt * jitter;
        let pos = cam + dir * t;
        let b = base_density(pos, L, noise, smp);
        let lod = max(t * 0.0022, dt * mix(0.55, 0.75, smoothstep(3000.0, 6000.0, t)));
        var d = clamp(erode(b, pos, L, lod, noise, smp), 0.0, 1.0);
        // The base thins out into haze instead of ending in a cut.
        d *= mix(0.30 + 0.70 * d, 1.0, smoothstep(0.02, 0.22, (pos.y - L.x) / thick));
        if (b <= -1.7) {
            clear_n += 1;
            if (f32(clear_n) * dt > coarse_dt) {
                fine = false;
            }
        } else {
            clear_n = 0;
        }
        if (d > 0.0) {
            var w = 1.0 - smoothstep(0.70 * P.cfg.w, P.cfg.w, t);
            if (share > 0) {
                let near = near_share(pos);
                w *= select(near, 1.0 - near, share == 2);
            }
            if (w > 0.0) {
                var lp = volume_light(pos, li, vol, smp);
                // The direct march outside the volume is coarser, so the two are blended over the
                // rim of the volume: a sudden change shows as a straight edge in an overcast.
                let rim = abs((pos.xz - P.vol.xy) / P.vol.z - vec2<f32>(0.5));
                let own = smoothstep(0.38, 0.485, max(rim.x, rim.y));
                if (lp.x < 0.0 || own > 0.0) {
                    if (t - lit_t > max(260.0, t * 0.07)) {
                        lit = march_light(pos, ln, 2, noise, smp);
                        lit_t = t;
                    }
                    lp = select(mix(lp, lit, own), lit, lp.x < 0.0);
                }
                // The billow between this point and the sun, which the light paths do not resolve:
                // it gives every lump its lit side and shades the clefts.
                let lp1 = pos + P.sun_dir.xyz * max(26.0, lod * 1.2);
                let nd = clamp(erode(base_density(lp1, L, noise, smp), lp1, L, max(lod, 14.0), noise, smp), 0.0, 1.0);
                var near_od = (nd * 0.75 + d * 0.25) * max(60.0, lod * 2.0) * sigma * 0.9 * (1.0 - smoothstep(60.0, 250.0, lod));
                // Far away a sample is a long piece of cloud that shades itself; without this the
                // odd sample on an edge shows as a loose white dot.
                let soft = smoothstep(25.0, 110.0, lod);
                near_od = max(near_od, soft * 0.45 * sigma * min(dt, 160.0) * mix(0.35, 1.0, d));
                var c = cloud_radiance(pos, L, lp, near_od, mu, soft);
                c = mix(c, haze_colour(mu), 1.0 - exp(-t / P.horizon.w));
                let a = 1.0 - exp(-d * sigma * dt * w);
                o.col += c * (a * o.trans);
                o.dist += t * a * o.trans;
                o.wsum += a * o.trans;
                o.trans *= 1.0 - a;
            }
        }
        ts += dt;
    }
    return o;
}

// Entry and exit of a ray through a layer, clipped to [0, tmax].
fn slab(cam: vec3<f32>, dir: vec3<f32>, L: vec4<f32>, tmax: f32) -> vec2<f32> {
    if (abs(dir.y) < 1e-4) {
        if (cam.y > L.x && cam.y < L.y) {
            return vec2<f32>(0.0, tmax);
        }
        return vec2<f32>(1e9, 0.0);
    }
    let ta = (L.x - cam.y) / dir.y;
    let tb = (L.y - cam.y) / dir.y;
    return vec2<f32>(max(min(ta, tb), 0.0), min(max(ta, tb), tmax));
}

// Part of the ray where the coordinate `a + b t` lies between `lo` and `hi`.
fn band(s: vec2<f32>, a: f32, b: f32, lo: f32, hi: f32) -> vec2<f32> {
    let d = select(b, select(-1e-5, 1e-5, b >= 0.0), abs(b) < 1e-5);
    let u = (lo - a) / d;
    let v = (hi - a) / d;
    return vec2<f32>(max(s.x, min(u, v)), min(s.y, max(u, v)));
}

// The part of the ray that can meet a layer: its slab and, if it belongs to a place, that place.
fn reach(cam: vec3<f32>, dir: vec3<f32>, L: vec4<f32>, tmax: f32) -> vec2<f32> {
    var s = slab(cam, dir, L, tmax);
    let place = place_of(L);
    if (place == 0 || s.y <= s.x) {
        return s;
    }
    if (place <= 3) {
        let lo = array<f32, 4>(0.0, -360.0, -1e6, -700.0);
        let hi = array<f32, 4>(0.0, 1e6, 9000.0, 2300.0);
        s = band(s, behind_front(cam), -dot(dir.xz, P.front.xy), lo[place], hi[place]);
    } else if (place == 4) {
        s = band(s, cam.z, dir.z, P.foehn.y - 3.0 * P.foehn.w - 2600.0, P.foehn.y + 2600.0);
    } else if (place == 5) {
        s = band(s, cam.z, dir.z, P.foehn_wall.w - 900.0, P.foehn_wall.w + 26000.0);
    } else {
        var lo = vec2<f32>(1e9);
        var hi = vec2<f32>(-1e9);
        for (var i = 0; i < 3; i++) {
            let v = P.valley[i];
            lo = min(lo, min(v.xy, v.zw));
            hi = max(hi, max(v.xy, v.zw));
        }
        s = band(s, cam.x, dir.x, lo.x - P.valley_l.w, hi.x + P.valley_l.w);
        s = band(s, cam.z, dir.z, lo.y - P.valley_l.w, hi.y + P.valley_l.w);
    }
    return select(vec2<f32>(1e9, -1.0), s, s.y > s.x);
}

// All layers, nearest first. `tfix`: reach for the layers that never go to the panorama.
fn march_clouds(cam: vec3<f32>, dir: vec3<f32>, t_from: f32, tmax: f32, tfix: f32, jitter: f32, share: i32, ln: i32, steps: i32,
        noise: texture_3d<f32>, smp: sampler, vol: texture_3d<f32>) -> March {
    var o = March(vec3<f32>(0.0), 1.0, 0.0, 0.0);
    let n = i32(P.cfg.x);
    var done = array<bool, 4>(false, false, false, false);
    for (var k = 0; k < n; k++) {
        var best = -1;
        var bt = 1e8;
        for (var i = 0; i < n; i++) {
            let fixed = place_of(P.layers[i]) > 3;
            if (!done[i] && !(fixed && share == 2)) {
                let s = reach(cam, dir, P.layers[i], select(tmax, tfix, fixed));
                if (s.x < bt) {
                    bt = s.x;
                    best = i;
                }
            }
        }
        if (best < 0) {
            break;
        }
        if (place_of(P.layers[best]) == 3 && behind_front(cam) > 900.0) {
            // From behind the line the deck is always in front of the roll cloud.
            for (var i = 0; i < n; i++) {
                if (!done[i] && place_of(P.layers[i]) == 1 && reach(cam, dir, P.layers[i], tmax).y > 0.0) {
                    best = i;
                }
            }
        }
        done[best] = true;
        let fixed = place_of(P.layers[best]) > 3;
        let s = reach(cam, dir, P.layers[best], select(tmax, tfix, fixed));
        let a = max(s.x, t_from);
        if (s.y > a) {
            o = march_layer(o, cam, dir, best, a, s.y, jitter, select(share, 0, fixed), ln, steps, noise, smp, vol);
        }
    }
    return o;
}

// Panorama mapping: azimuth across, elevation up with the resolution gathered at the horizon,
// where distant cloud is.
const PANO_EL: f32 = 0.96;
// Radiance is stored divided by 256: half floats end at 65504 and a sunlit rim exceeds that.
const PANO_SCALE: f32 = 0.00390625;

fn pano_uv(d: vec3<f32>) -> vec2<f32> {
    let az = atan2(d.x, -d.z);
    let el = asin(clamp(d.y, -1.0, 1.0));
    let v = sign(el) * sqrt(min(abs(el) / PANO_EL, 1.0));
    return vec2<f32>(az / TAU + 0.5, 0.5 - 0.5 * v);
}

fn pano_dir(uv: vec2<f32>) -> vec3<f32> {
    let az = (uv.x - 0.5) * TAU;
    let v = 1.0 - 2.0 * uv.y;
    let el = sign(v) * v * v * PANO_EL;
    return vec3<f32>(sin(az) * cos(el), sin(el), -cos(az) * cos(el));
}
