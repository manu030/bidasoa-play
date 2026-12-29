// Procedural surface detail on top of StandardMaterial (see crates/app/src/surface.rs).
// Modes: 0 terrain, 1 facade, 2 roof, 3 foliage, 4 pavement, 5 plain.
// Coordinates: render space, x east, y up, z south. The floating origin moves in steps of
// 256 m, so world-anchored patterns whose period divides 256 m do not jump on a rebase.
import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing};
import bevy_pbr::render::mesh_view_bindings::{view, globals};
import bevy_pbr::render::pbr_bindings;

struct SurfaceParams {
    cfg: vec4<f32>,
    wind: vec4<f32>,
    // cloud layer casting shadows: base m, top m, coverage, kind
    cloud: vec4<f32>,
    // xy noise offset of the render origin at globals.time = 0, zw its rate m/s
    cloud_o: vec4<f32>,
    // xyz direction to the sun, w shadow strength
    cloud_sun: vec4<f32>,
    // x autumn, y spring, z winter 0..1, w snow line m
    season: vec4<f32>,
    // per material layer: rgb mean albedo, w repeats per metre
    layers: array<vec4<f32>, 24>,
    // xyz camera (render space), w leaf radius m; used by foliage.wesl
    cam: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> sp: SurfaceParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var detail_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var detail_smp: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var layer_albedo: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var layer_smp: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var layer_normal: texture_2d_array<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(106) var cloud_noise: texture_3d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var cloud_noise_smp: sampler;

// Unclamped density of the cloud field at one height in the lower part of the layer, about 1 per
// 60 m inwards from the edge: the coverage half of base_density() in cloud_field.wesl (same
// noise, cells, warp and drift). Keep the two in step. Three reads.
fn cloud_cover(xz: vec2<f32>, L: vec4<f32>) -> f32 {
    let thick = L.y - L.x;
    let hh = 0.20;
    let o = sp.cloud_o.xy + sp.cloud_o.zw * globals.time;
    let kind = L.w;
    let w = vec3<f32>(xz.x + o.x, L.x + thick * hh, xz.y + o.y);
    let cell = mix(clamp(thick * 6.0, 6500.0, 12000.0), 9000.0, kind);
    let q = vec3<f32>(w.x, w.y * mix(1.0, 3.0, kind), w.z) / cell;
    let bigs = textureSampleLevel(cloud_noise, cloud_noise_smp, vec3<f32>(w.x, 0.0, w.z) / 31000.0 + vec3<f32>(0.0, 0.37, 0.0), 0.0);
    let warp = (bigs.rg - vec2<f32>(0.5)) * 0.9;
    let s1 = textureSampleLevel(cloud_noise, cloud_noise_smp, q + vec3<f32>(warp.x, 0.0, warp.y), 0.0).r;
    let r2 = vec2<f32>(0.788 * w.x - 0.616 * w.z, 0.616 * w.x + 0.788 * w.z) / (cell * 1.873);
    let s2 = textureSampleLevel(cloud_noise, cloud_noise_smp, vec3<f32>(r2.x + 0.37, q.y * 0.61 + 0.21, r2.y + 0.59) - vec3<f32>(warp.y, 0.0, warp.x) * 0.5, 0.0).r;
    let n = clamp(0.5 + ((s1 * 0.60 + s2 * 0.40) - 0.5) * 1.30, 0.0, 1.0);
    let cov = L.z;
    let c = clamp(cov * 0.78 + (bigs.b - 0.5) * 2.0 * min(cov, 1.0 - cov) * 1.5, 0.0, 1.0);
    let hb = hh - (s2 - 0.5) * 0.16;
    let deep = clamp((n - (1.0 - c)) / 0.30, 0.0, 1.0);
    let top = mix(0.34, 0.98, smoothstep(0.05, 0.85, deep) * smoothstep(0.12, 0.50, c));
    let x = clamp(hb / top, 0.0, 1.0);
    let cu = (n - (1.0 - c * (0.55 + 0.45 * sqrt(max(1.0 - x * x * x, 0.0))))) / 0.10;
    let ns = n * 0.80 + bigs.b * 0.20;
    var st = (ns - 0.045 - (1.0 - cov) * 0.75) / 0.22;
    st *= 0.22 + 0.78 * smoothstep(0.25, 0.75, s2 * 0.55 + s1 * 0.25 + bigs.b * 0.20);
    return mix(cu, st, kind);
}

// Shadow of the cloud layer at a render-space point: 0 lit .. 1 under thick cloud. Taken where
// the ray towards the sun crosses the lower part of the layer, so shadows sit under the clouds
// that are drawn.
fn cloud_shadow(wp: vec3<f32>) -> f32 {
    let strength = sp.cloud_sun.w;
    if (strength <= 0.0) {
        return 0.0;
    }
    let L = sp.cloud;
    let thick = L.y - L.x;
    let hh = 0.20;
    let y = L.x + thick * hh;
    if (wp.y >= y || thick < 1.0) {
        return 0.0;
    }
    let sun = sp.cloud_sun.xyz;
    let pos = wp + sun * ((y - wp.y) / max(sun.y, 0.06));
    // Soft edge: the penumbra of a cloud a kilometre up is tens of metres wide.
    return smoothstep(-0.4, 2.0, cloud_cover(pos.xz, L)) * strength;
}

// Street lighting seen from the air: one lamp per 32 m cell (the period divides the 256 m
// floating-origin step), a warm pool of light on the ground a few metres wide. When a pool is
// smaller than a pixel it is widened and dimmed by the same factor, so a distant town keeps its
// total glow instead of flickering. Returns output-referred radiance.
fn street_lamps(xz: vec2<f32>, px: f32) -> vec3<f32> {
    let cs = 32.0;
    let g = xz / cs;
    let id = floor(g);
    let h = h21(id + vec2<f32>(3.1, 7.7));
    let ctr = (id + vec2<f32>(0.5) + (vec2<f32>(h21(id + vec2<f32>(11.3, 1.9)), h21(id + vec2<f32>(5.7, 23.1))) - vec2<f32>(0.5)) * 0.6) * cs;
    let r0 = 5.0;
    let r = max(r0, px * 1.1);
    let dd = xz - ctr;
    let pool = exp(-dot(dd, dd) / (r * r)) * (r0 * r0) / (r * r);
    // Mostly warm white LED, some old sodium.
    let tint = mix(vec3<f32>(1.0, 0.80, 0.52), vec3<f32>(1.0, 0.58, 0.22), step(0.72, h));
    return tint * pool * step(0.22, h) * 0.95;
}

// Layer indices (order of LAYERS in surface.rs).
const L_RUNWAY: i32 = 0;
const L_ROAD: i32 = 1;
const L_CONCRETE: i32 = 2;
const L_GRASS: i32 = 3;
const L_GRASS_ROCK: i32 = 4;
const L_FOREST: i32 = 5;
const L_FARM: i32 = 6;
const L_SAND: i32 = 7;
const L_ROCK: i32 = 9;
const L_GRAVEL: i32 = 10;
const L_ROOF_CLAY: i32 = 11;
const L_ROOF_METAL: i32 = 12;
const L_ROOF_GREY: i32 = 13;
const L_PLASTER: i32 = 14;
const L_PAINTED: i32 = 15;
const L_BRICK: i32 = 16;
const L_STONE: i32 = 17;
const L_WALL_CONCRETE: i32 = 18;
const L_PAVING: i32 = 19;
const L_BARK: i32 = 20;

struct Layer {
    // albedo relative to the layer mean (1 = average), so it can modulate any base colour
    rel: vec3<f32>,
    // true albedo
    alb: vec3<f32>,
    rough: f32,
    // tangent-space normal xy
    n: vec2<f32>,
}

// `p` in metres; explicit gradients so the call is legal anywhere.
fn layer(i: i32, p: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> Layer {
    let info = sp.layers[i];
    let uv = p * info.w;
    let a = textureSampleGrad(layer_albedo, layer_smp, uv, i, gx * info.w, gy * info.w);
    let n = textureSampleGrad(layer_normal, layer_smp, uv, i, gx * info.w, gy * info.w);
    var o: Layer;
    o.alb = a.rgb;
    // The floor only guards against zero: asphalt has a mean of 0.012 to 0.017 and a higher floor tints it red.
    o.rel = a.rgb / max(info.rgb, vec3<f32>(0.002));
    o.rough = a.a;
    o.n = n.rg * 2.0 - 1.0;
    return o;
}

fn h11(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 3.7) * 43758.5453);
}

fn h21(q: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(q.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Antialiased box: 1 inside |p| < hs, filtered over `w`.
fn rbox(p: vec2<f32>, hs: vec2<f32>, w: vec2<f32>) -> f32 {
    let d = abs(p) - hs;
    let a = 1.0 - smoothstep(-w.x, w.x, d.x);
    let b = 1.0 - smoothstep(-w.y, w.y, d.y);
    return a * b;
}

// FACADE BEGIN ------------------------------------------------------------------------------
// Walls from the baked module atlas (tools/assets/bake_facades.py). One module = one window bay by
// one storey. Which module goes where is an estimate from the kind and period of the building:
// `module_at` and `accent_of` are the same functions as in crates/app/src/scenery/facade.rs.
const FAC_LAYER: i32 = 21;
const FAC_W: f32 = 3.0;
const FAC_H: f32 = 3.1;

fn fh(a: u32, b: u32) -> u32 {
    var h = (a * 0x9E3779B1u) ^ (b * 0x85EBCA77u);
    h ^= h >> 15u;
    h = h * 0xC2B2AE3Du;
    h ^= h >> 13u;
    return h;
}

fn sel(c: bool, a: u32, b: u32) -> u32 { return select(b, a, c); }

fn module_at(fam: u32, seed: u32, col: i32, cols: i32, row: i32, rows: i32) -> u32 {
    if (row < 0) { return 39u; }
    let b = fh(seed, 7u);
    if (row >= rows && ((fam == 1u && b % 2u == 0u) || (fam == 6u && b % 3u != 0u) || (fam == 0u && b % 3u == 0u))) { return 7u; }
    if (cols == 0 || col < 0 || col >= cols || row >= rows) {
        if (fam == 10u) { return 31u; }
        if (fam == 5u) { return 33u; }
        return 0u;
    }
    let c = u32(min(col, cols - 1 - col));
    let k = fh(seed, 100u + c) % 8u;
    let one = fh(seed, 1000u + u32(col) * 37u + u32(row) * 101u) % 8u;
    let door = i32(fh(seed, 11u) % u32(cols));
    let g = row == 0;
    let top = row == rows - 1;
    switch (fam) {
        case 0u: {
            if (g) {
                if (col == door) { return sel(b % 5u == 0u, 25u, 24u); }
                if (one < 2u) { return 28u + (b / 8u) % 2u; }
                return sel(one < 5u, 32u, 31u);
            }
            if (b % 3u == 0u && top) { return sel(k < 5u, 8u, 7u); }
            if (k < 3u) { return 6u; }
            if (k == 3u) { return 5u; }
            return sel(one < 2u, 4u, 3u);
        }
        case 1u: {
            if (g) {
                if (col == door) { return sel(cols > 3, 25u, 24u); }
                return sel(one < 4u, 32u, 31u);
            }
            if (b % 2u == 0u && top) { return sel(k < 5u, 8u, 7u); }
            if (row == 1 && c == (u32(cols) - 1u) / 2u && b % 3u != 0u) { return 6u; }
            if (k < 1u) { return 0u; }
            return sel(one < 2u, 4u, 3u);
        }
        case 2u: {
            if (g) {
                if (col == door) { return 26u; }
                if (b % 4u == 0u) { return sel(one < 4u, 27u, 0u); }
                if (one < 3u) { return 28u; }
                if (one < 5u) { return 29u; }
                return sel(one < 7u, 30u, 18u);
            }
            if (k == 0u) { return sel(b % 2u == 0u, 18u, 0u); }
            if (k < 4u) {
                if (one < 3u) { return 16u; }
                return sel(one < 5u, 17u, 15u);
            }
            if (k == 4u) { return 19u; }
            if (one < 3u) { return 13u; }
            return sel(b % 2u == 0u, 14u, 12u);
        }
        case 3u: {
            if (g) {
                if (col == door) { return 26u; }
                if (one < 4u) { return 36u; }
                return sel(one < 6u, 23u, 30u);
            }
            if (k < 3u) { return 22u; }
            if (k < 5u) { return 20u; }
            return sel(k < 7u, 21u, 23u);
        }
        case 6u: {
            if (g) {
                if (col == door) { return 24u; }
                if (one < 1u) { return 27u; }
                return sel(one < 7u, 3u, 0u);
            }
            if (b % 3u != 0u && top) { return sel(k < 5u, 8u, 7u); }
            if (one < 2u) { return 4u; }
            return sel(k == 0u, 5u, 3u);
        }
        case 4u: {
            if (g) {
                if (col == door) { return 24u; }
                if (one < 1u) { return 27u; }
                if (one < 3u) { return 0u; }
                return sel(b % 2u == 0u, 2u, 3u);
            }
            if (k < 2u) { return k; }
            if (k == 2u) { return 5u; }
            return sel(b % 2u == 0u, 2u, 3u);
        }
        case 5u: {
            if (g) {
                if (k < 2u) { return 35u; }
                return sel(col == door, 24u, 33u);
            }
            return sel(top && b % 3u != 0u, 34u, 33u);
        }
        case 7u: {
            if (g) {
                if (col == door) { return 26u; }
                return sel(b % 2u == 0u, 36u, 37u);
            }
            return sel(b % 3u == 0u, 36u, 37u);
        }
        case 8u: {
            if (g) {
                if (col == door) { return 24u; }
                if (one < 3u) { return 28u; }
                if (one < 5u) { return 29u; }
                return sel(one < 6u, 30u, 31u);
            }
            if (k == 0u && cols > 2 && !top) { return 10u; }
            return sel(k < 4u, 5u, 11u);
        }
        case 10u: { return sel(!g && k < 3u && row == 1, 11u, 31u); }
        default: {
            if (g && col == door) { return 27u; }
            return sel(k == 0u, 1u, 0u);
        }
    }
}

fn accent_of(fam: u32, seed: u32) -> vec3<f32> {
    let i = fh(seed, 31u) % 6u;
    if (fam == 0u || fam == 1u || fam == 6u) {
        switch (i) {
            case 0u: { return vec3<f32>(0.165, 0.022, 0.018); }
            case 1u: { return vec3<f32>(0.020, 0.075, 0.042); }
            case 2u: { return vec3<f32>(0.150, 0.030, 0.020); }
            case 3u: { return vec3<f32>(0.115, 0.052, 0.026); }
            case 4u: { return vec3<f32>(0.018, 0.060, 0.120); }
            default: { return vec3<f32>(0.030, 0.095, 0.050); }
        }
    }
    if (fam == 2u) {
        switch (i) {
            case 0u: { return vec3<f32>(0.27, 0.115, 0.068); }
            case 1u: { return vec3<f32>(0.33, 0.165, 0.095); }
            case 2u: { return vec3<f32>(0.20, 0.085, 0.055); }
            case 3u: { return vec3<f32>(0.36, 0.22, 0.13); }
            case 4u: { return vec3<f32>(0.24, 0.10, 0.07); }
            default: { return vec3<f32>(0.30, 0.14, 0.085); }
        }
    }
    switch (i) {
        case 0u: { return vec3<f32>(0.12, 0.055, 0.028); }
        case 1u: { return vec3<f32>(0.022, 0.065, 0.045); }
        case 2u: { return vec3<f32>(0.10, 0.11, 0.12); }
        case 3u: { return vec3<f32>(0.16, 0.030, 0.022); }
        case 4u: { return vec3<f32>(0.025, 0.055, 0.11); }
        default: { return vec3<f32>(0.19, 0.095, 0.045); }
    }
}

struct Fac {
    col: vec3<f32>,
    n: vec3<f32>,
    rough: f32,
    refl: f32,
    ao: f32,
    emissive: vec3<f32>,
}

struct FacUv { layer: i32, org: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, m: f32 }

fn fac_uv(u: FacUv, f: vec2<f32>) -> vec2<f32> {
    let q = clamp(f, vec2<f32>(u.m), vec2<f32>(1.0 - u.m));
    return u.org + vec2<f32>(q.x, 1.0 - q.y) * 0.5;
}

fn fac_h(u: FacUv, f: vec2<f32>) -> f32 {
    return textureSampleGrad(layer_normal, layer_smp, fac_uv(u, f), u.layer, u.gx, u.gy).a;
}

// uv: bays from the left, storeys from the ground. code: seed, family + 16 bays + 1024 storeys.
// eave: height of the eave in storeys.
fn facade(wp: vec3<f32>, gn: vec3<f32>, V: vec3<f32>, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, code: vec2<f32>, wall: vec3<f32>, eave: f32, dist: f32, sun: vec3<f32>, night: f32) -> Fac {
    let seed = u32(code.x + 0.5);
    let pk = u32(code.y + 0.5);
    let fam = pk % 16u;
    let cols = i32((pk / 16u) % 64u);
    let rows = i32(pk / 1024u);
    let T = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), gn) + vec3<f32>(1e-5, 0.0, 0.0));
    let cell = floor(uv);
    let mid = module_at(fam, seed, i32(cell.x), cols, i32(cell.y), rows);
    let hc = f32(fh(seed, 5000u + u32(i32(cell.x) + 8) * 131u + u32(i32(cell.y) + 8) * 17u) % 1024u) / 1024.0;
    let hd = fract(hc * 37.31);
    var f = uv - cell;

    // Texture gradients, limited so that the smallest mip used still keeps the modules apart.
    let fp = max(length(dx), length(dy));
    let cap = min(1.0, 0.14 / max(fp, 1e-5));
    var u: FacUv;
    u.layer = FAC_LAYER + i32(mid / 4u);
    u.org = vec2<f32>(f32(mid % 2u), f32((mid % 4u) / 2u)) * 0.5;
    u.gx = vec2<f32>(dx.x, -dx.y) * 0.5 * cap;
    u.gy = vec2<f32>(dy.x, -dy.y) * 0.5 * cap;
    u.m = min(0.5 * max(fp * cap, 1.0 / 256.0), 0.45);

    // Relief: march the view ray through the baked depth, then a second short march to the sun.
    let near = 1.0 - smoothstep(90.0, 170.0, dist);
    var sh = 0.0;
    if (near > 0.01) {
        let vt = vec3<f32>(dot(V, T), V.y, max(dot(V, gn), 0.22));
        let slide = -vt.xy / vt.z * 0.60 * near / vec2<f32>(FAC_W, FAC_H);
        let steps = i32(mix(8.0, 20.0, 1.0 - smoothstep(15.0, 90.0, dist)));
        let st = 1.0 / f32(steps);
        var q = f - slide * 0.25;      // enters 0.15 m in front of the wall plane
        var ray = 1.0;
        var h = fac_h(u, q);
        var hp = h;
        for (var i = 0; i < steps; i++) {
            if (h >= ray) { break; }
            hp = h;
            q += slide * st;
            ray -= st;
            h = fac_h(u, q);
        }
        let a = h - ray;
        let b = (ray + st) - hp;
        q -= slide * st * clamp(a / max(a + b, 1e-4), 0.0, 1.0);
        f = q;
        let sl = vec3<f32>(dot(sun, T), sun.y, dot(sun, gn));
        if (sl.z > 0.03 && sun.y > 0.0) {
            let h0 = fac_h(u, f);
            let sd = sl.xy / max(sl.z, 0.15) * 0.60 / vec2<f32>(FAC_W, FAC_H);
            for (var i = 1; i <= 7; i++) {
                let t = (1.0 - h0) * f32(i) / 7.0;
                sh = max(sh, smoothstep(0.02, 0.07, fac_h(u, f + sd * t) - (h0 + t)));
            }
            sh *= near;
        }
    }
    let t0 = fac_uv(u, f);
    var a = textureSampleGrad(layer_albedo, layer_smp, t0, u.layer, u.gx, u.gy);
    let nn = textureSampleGrad(layer_normal, layer_smp, t0, u.layer, u.gx, u.gy);
    // Bays smaller than a pixel: the average wall, so that far towns do not shimmer.
    let far = smoothstep(0.45, 1.4, fp);
    a = mix(a, vec4<f32>(0.70, 0.07, 0.14, 0.5), far);
    let w_other = clamp(1.0 - a.r - a.g - a.b, 0.0, 1.0);
    let v = a.a;

    // Wall material of the building.
    let pick = fh(seed, 61u) % 100u;
    var li = L_PLASTER;
    var own = 0.0;
    if (fam == 5u) { li = L_ROOF_METAL; }
    else if (fam == 2u) { if (pick < 38u) { li = L_BRICK; own = 0.35; } else if (pick < 60u) { li = L_WALL_CONCRETE; } else { li = L_PAINTED; } }
    else if (fam == 3u || fam == 7u) { li = L_WALL_CONCRETE; if (pick < 25u) { li = L_BRICK; own = 0.3; } }
    else if (pick > 55u) { li = L_PAINTED; }
    let pm = vec2<f32>(uv.x * FAC_W, uv.y * FAC_H);
    let gpx = vec2<f32>(dx.x * FAC_W, dx.y * FAC_H);
    let gpy = vec2<f32>(dy.x * FAC_W, dy.y * FAC_H);
    let l = layer(li, pm, gpx, gpy);
    let ls = layer(L_STONE, pm + vec2<f32>(hc, 0.0), gpx, gpy);
    let fw = 1.0 - smoothstep(180.0, 900.0, dist);
    let d1 = textureSampleGrad(detail_tex, detail_smp, pm / 7.0 + vec2<f32>(code.x * 0.013, 0.0), gpx / 7.0, gpy / 7.0);
    let dv = textureSampleGrad(detail_tex, detail_smp, pm * vec2<f32>(0.55, 0.035) + vec2<f32>(code.x * 0.037, 0.3), gpx * vec2<f32>(0.55, 0.035), gpy * vec2<f32>(0.55, 0.035));
    let rel = mix(vec3<f32>(1.0), clamp(l.rel, vec3<f32>(0.6), vec3<f32>(1.4)), 0.75 * fw);
    var wc = mix(wall * rel, l.alb * 1.1, own * fw) * (v * 2.0);

    // Corner stones on the older kinds.
    let hm = uv.y * FAC_H;
    var stone = vec3<f32>(0.40, 0.345, 0.265);
    if (fam == 2u || fam == 3u || fam == 7u || fam == 5u) { stone = vec3<f32>(0.37, 0.36, 0.34); }
    stone *= mix(vec3<f32>(1.0), clamp(ls.rel, vec3<f32>(0.6), vec3<f32>(1.35)), 0.6 * fw);
    if (cols > 0 && (fam == 0u || fam == 1u || fam == 8u || fam == 6u)) {
        let end = min(uv.x, f32(cols) - uv.x) * FAC_W;
        let r = floor(hm / 0.42);
        let q = 1.0 - smoothstep(-0.015, 0.015, end - mix(0.30, 0.52, fract(r * 0.5) * 2.0));
        let j = smoothstep(0.0, 0.03, abs(fract(hm / 0.42) - 0.5) * -2.0 + 1.0);
        wc = mix(wc, stone * (0.8 + 0.2 * j), q * step(0.0, hm) * (1.0 - far));
    }

    let other = select(stone * v * 2.1, vec3<f32>(v * v * 1.05, v * v * 1.03, v * v * 0.98), v > 0.66 || v < 0.36);
    let acc = mix(accent_of(fam, seed) * v * 2.0, vec3<f32>(0.62, 0.58, 0.50), smoothstep(0.80, 0.94, v));

    // Weather: rain runs, splashed foot of the wall, dark strip under the eave.
    let runs = smoothstep(0.55, 0.90, dv.r) * 0.20 + (d1.g - 0.5) * 0.22;
    let foot = (1.0 - smoothstep(0.0, 1.5, hm)) * (0.25 + 0.5 * d1.r);
    let under = max(eave - uv.y, 0.0) * FAC_H;
    let soffit = exp(-under / 0.55) * step(uv.y, eave + 0.01);
    let dirt = clamp(1.0 - max(runs, 0.0) - foot * 0.75, 0.35, 1.1);
    let tone = mix(vec3<f32>(1.0), vec3<f32>(0.80, 0.80, 0.74), clamp(runs + foot, 0.0, 1.0));

    // Glass: what is behind it, and the sky it mirrors. Every pane sits at a slightly different angle.
    let tilt = vec3<f32>((hc - 0.5) * 0.05, (hd - 0.5) * 0.06, 0.0);
    let gnn = normalize(gn + T * tilt.x + vec3<f32>(0.0, tilt.y, 0.0));
    let R = reflect(-V, gnn);
    let fres = 0.05 + 0.95 * pow(1.0 - clamp(dot(gnn, V), 0.0, 1.0), 5.0);
    // Net curtains over the whole pane, drawn curtains at the sides, or a blind part of the way down.
    let folds = 0.86 + 0.14 * sin(f.x * 95.0 + hc * 40.0);
    let kind = fract(hc * 91.7);
    var curtain = smoothstep(0.20, 0.26, abs(f.x - 0.5) + 0.10 * hd) * folds;
    if (kind < 0.42) { curtain = 0.85 * folds; } else if (kind < 0.72) { curtain = smoothstep(0.0, 0.02, f.y - 0.35 - 0.4 * hd); }
    var glass = mix(vec3<f32>(0.085, 0.092, 0.100), vec3<f32>(0.46, 0.44, 0.40), curtain * 0.72);
    glass = mix(glass, vec3<f32>(0.05, 0.075, 0.085), smoothstep(0.8, 0.95, v));
    let day = 1.0 - night;
    let sky = mix(vec3<f32>(0.62, 0.68, 0.74), vec3<f32>(0.20, 0.34, 0.60), clamp(R.y * 1.6, 0.0, 1.0));
    let ground = vec3<f32>(0.13, 0.13, 0.11);
    let mirror = mix(ground, sky, smoothstep(-0.06, 0.10, R.y + (d1.r - 0.5) * 0.12)) * (0.20 + 0.8 * fres);

    var o: Fac;
    o.col = (wc * a.r * dirt + acc * a.g * mix(1.0, dirt, 0.6) + other * w_other * mix(1.0, dirt, 0.8)) * tone + glass * a.b;
    let ao = mix(1.0, 0.30 + 0.70 * nn.b, 1.0 - far);
    let gao = 1.0 - 0.45 * exp(-max(hm, 0.0) / 0.7);
    o.ao = max(ao * gao * (1.0 - 0.45 * soffit), 0.32);
    let lit_side = clamp(dot(gn, sun) * 4.0, 0.0, 1.0);
    // The baked relief casts its shadow in the sun, and the overhang one at the top of the wall.
    let over = select(0.0, 0.42, fam == 0u || fam == 1u || fam == 4u || fam == 6u);
    let drop = over * max(sun.y, 0.0) / max(dot(gn, sun), 0.08);
    let esh = (1.0 - smoothstep(drop - 0.05, drop + 0.05, under)) * step(uv.y, eave) * step(0.01, over);
    o.col *= mix(1.0, 0.36, max(sh, esh * (1.0 - far)) * lit_side) ; // the occlusion goes into the ambient light only
    let g = a.b;
    // Light that sunlit ground and the walls across the street throw back: shaded walls are not black.
    let bounce = vec3<f32>(0.105, 0.098, 0.088) * smoothstep(0.0, 0.5, sun.y) * day * (0.55 + 0.45 * exp(-max(hm, 0.0) / 9.0));
    o.emissive = mirror * g * day * 0.55 + o.col * bounce * o.ao * (1.0 - g) * (1.0 - 0.6 * lit_side);
    // Lit rooms at night.
    let lp = select(0.36, 0.75, i32(cell.y) == 0 && mid >= 28u && mid <= 29u);
    let lit = mix(step(hc, lp), lp, far);
    let warm = mix(vec3<f32>(1.0, 0.66, 0.34), vec3<f32>(1.0, 0.90, 0.74), hd);
    let room = 0.45 + 0.55 * smoothstep(1.0, 0.1, length((f - vec2<f32>(0.5, 0.62)) * vec2<f32>(1.6, 1.8)));
    o.emissive += warm * lit * g * room * night * mix(1.0, 0.7, curtain);
    o.rough = mix(mix(0.88, l.rough, fw * a.r), 0.08, g);
    o.refl = mix(0.30, 0.70, g);
    let bump = (T * nn.r + vec3<f32>(0.0, 1.0, 0.0) * nn.g) * 2.0 - T - vec3<f32>(0.0, 1.0, 0.0);
    let grain = (T * l.n.x + vec3<f32>(0.0, l.n.y, 0.0)) * 0.55 * a.r * fw * (1.0 - smoothstep(20.0, 160.0, dist));
    o.n = normalize(gn + bump * 1.1 * (1.0 - far) * (1.0 - smoothstep(300.0, 700.0, dist)) + grain + (gnn - gn) * g);
    return o;
}
// FACADE END --------------------------------------------------------------------------------

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material.flags, pbr_input.material.alpha_cutoff, pbr_input.material.base_color);

    let mode = sp.cfg.x;
    let strength = sp.cfg.w;
    let night = sp.cfg.z;
    let wp = in.world_position.xyz;
    let dist = length(view.world_position - wp);
    let gn = normalize(in.world_normal);
    var col = pbr_input.material.base_color.rgb;
    var N = pbr_input.N;
    var rough = pbr_input.material.perceptual_roughness;
    var emissive = pbr_input.material.emissive.rgb;
    var refl = pbr_input.material.reflectance;
    var emissive_exposure = pbr_input.material.emissive.a;

    // The coarse satellite level averages towns and bare plots to a pink that no ground has:
    // lift green up to the mean of the other two until the aerial photos load.
    // The aerial photos have a slight magenta cast on paved ground: the same cure, only for greys.
    if (mode < 0.5) {
        let hi = max(col.r, max(col.g, col.b));
        let greyish = 1.0 - smoothstep(0.22, 0.45, (hi - min(col.r, min(col.g, col.b))) / max(hi, 0.02));
        col.g += max(0.5 * (col.r + col.b) - col.g, 0.0) * max(0.85 * smoothstep(3.0, 9.0, sp.cfg.y), greyish);
    }

    // Season on the orthophoto (which shows late spring to summer). Also on the lowest preset.
    var snow = 0.0;
    if (mode < 0.5 && sp.season.x + sp.season.y + sp.season.z > 0.0) {
        let n1 = textureSample(detail_tex, detail_smp, wp.xz / 256.0 + vec2<f32>(0.17, 0.43));
        let n2 = textureSample(detail_tex, detail_smp, wp.xz / 32.0 + vec2<f32>(0.53, 0.29));
        let l = luma(col);
        // Thresholds measured against the WorldCover classes on both imagery sources: woods average
        // 0.10 in luminance and meadows 0.19; the aerial photos are bluish, so green is judged against
        // red, and blue only rules out water and shadowed pavement.
        let green = smoothstep(0.08, 0.28, (col.g - col.r) / (l + 0.02)) * (1.0 - smoothstep(0.15, 0.55, (col.b - col.g) / (l + 0.02)));
        let forest = green * (1.0 - smoothstep(0.11, 0.17, l));
        let meadow = green * (1.0 - forest);
        // Beech and oak turn, conifer plantations do not: large patches stay green.
        let leafy = forest * smoothstep(0.38, 0.52, n1.r * 0.7 + n2.r * 0.3 + 0.10 * smoothstep(150.0, 500.0, wp.y));
        let high = smoothstep(120.0, 450.0, wp.y);
        let rust = mix(vec3<f32>(1.85, 1.18, 0.45), vec3<f32>(2.10, 1.00, 0.42), n2.g) * (l + 0.012);
        col = mix(col, rust, leafy * sp.season.x * mix(0.45, 0.85, high));
        col = mix(col, col * vec3<f32>(1.10, 0.98, 0.80), meadow * sp.season.x * 0.6);
        col = mix(col, vec3<f32>(1.22, 1.02, 0.80) * (l + 0.02), leafy * sp.season.z * 0.8);
        col = mix(col, col * vec3<f32>(1.02, 0.96, 0.86), meadow * sp.season.z * 0.5);
        col = mix(col, col * vec3<f32>(0.98, 1.14, 0.78), meadow * sp.season.y * 0.8);
        col = mix(col, col * vec3<f32>(1.14, 1.26, 0.82), leafy * sp.season.y * 0.7);
        // Snow above the line in winter: patchy at its edge, blown off steep rock, thin under trees.
        if (sp.season.z > 0.0 && wp.y > sp.season.w - 90.0) {
            let edge = wp.y + (n1.r - 0.5) * 170.0 + (n2.r - 0.5) * 90.0;
            snow = sp.season.z * smoothstep(sp.season.w, sp.season.w + 130.0, edge) * (1.0 - smoothstep(0.22, 0.50, 1.0 - gn.y)) * (1.0 - 0.45 * forest);
        }
    }

    // The aerial photos are bluish on grass and woods (emerald meadows); the satellite is not.
    if (mode < 0.5) {
        let g = smoothstep(0.08, 0.28, (col.g - col.r) / (luma(col) + 0.02)) * smoothstep(-0.05, 0.10, (col.g - col.b) / (luma(col) + 0.02));
        col *= mix(vec3<f32>(1.0), vec3<f32>(1.20, 0.98, 0.70), g * (1.0 - smoothstep(3.0, 9.0, sp.cfg.y)));
    }

    if (strength > 0.0 && mode < 0.5) {
        // ---------------- terrain ----------------
        // Each octave is read only where it still shows (its weight below is zero further away).
        let dpdx_xz = dpdx(wp.xz);
        let dpdy_xz = dpdy(wp.xz);
        var d0 = vec4<f32>(0.5);
        var d1 = vec4<f32>(0.5);
        var d2 = vec4<f32>(0.5);
        if (dist < 45.0) { d0 = textureSampleGrad(detail_tex, detail_smp, wp.xz / 0.5, dpdx_xz / 0.5, dpdy_xz / 0.5); }
        if (dist < 450.0) { d1 = textureSampleGrad(detail_tex, detail_smp, wp.xz / 4.0 + vec2<f32>(0.31, 0.17), dpdx_xz / 4.0, dpdy_xz / 4.0); }
        if (dist < 3500.0) { d2 = textureSampleGrad(detail_tex, detail_smp, wp.xz / 32.0 + vec2<f32>(0.37, 0.61), dpdx_xz / 32.0, dpdy_xz / 32.0); }
        let d3 = textureSample(detail_tex, detail_smp, wp.xz / 256.0 + vec2<f32>(0.71, 0.13));
        let f0 = 1.0 - smoothstep(6.0, 45.0, dist);
        let f1 = 1.0 - smoothstep(60.0, 450.0, dist);
        let f2 = 1.0 - smoothstep(500.0, 3500.0, dist);
        let f3 = 1.0 - smoothstep(4000.0, 22000.0, dist);
        // Coarse imagery seen from close by (the fine tiles are still loading, or there are none):
        // a town averages to a pale beige that reads as sand. cfg.y is the size of an imagery texel
        // in metres. Bright ground is pulled to a neutral mid tone until the real photo arrives.
        let coarse = smoothstep(3.0, 9.0, sp.cfg.y) * (1.0 - smoothstep(1200.0, 5000.0, dist));
        if (coarse > 0.0) {
            let l0 = luma(col);
            let l1 = min(l0, 0.10 + 0.32 * max(l0 - 0.10, 0.0));
            // Towns average to pink or beige there (0.43, 0.29, 0.22 in Irun); their photo is a neutral grey.
            let town = smoothstep(0.10, 0.25, l0) * (1.0 - smoothstep(0.0, 0.12, (col.g - col.r) / (l0 + 0.02)));
            let grey = mix(col, vec3<f32>(l0) * vec3<f32>(1.02, 1.0, 0.96), 0.85 * town);
            col = mix(col, grey * (l1 / max(l0, 0.01)), coarse);
        }
        // The photo averaged over about 16 m and 2.5 m (both on the chosen side of any texel size).
        let uv_m = max(length(dpdx_xz), length(dpdy_xz)) / max(max(length(dpdx(in.uv)), length(dpdy(in.uv))), 1e-7);
        let texels = f32(textureDimensions(pbr_bindings::base_color_texture).x);
        let wide3 = textureSampleLevel(pbr_bindings::base_color_texture, pbr_bindings::base_color_sampler, in.uv, log2(max(16.0 * texels / uv_m, 1.0))).rgb;
        // Close up the photo is only stains: half of its fine contrast gives way to the materials below.
        let near = (1.0 - smoothstep(70.0, 300.0, dist)) * (1.0 - smoothstep(0.05, 0.25, 1.0 - gn.y)) * (1.0 - coarse);
        if (near > 0.0) {
            let soft = textureSampleLevel(pbr_bindings::base_color_texture, pbr_bindings::base_color_sampler, in.uv, log2(max(2.5 * texels / uv_m, 1.0))).rgb;
            col = mix(col, soft * pbr_bindings::material.base_color.rgb, 0.55 * near);
        }
        // Concrete and gravel are 0.25 to 0.35 bright, the photo has them burnt out at 0.5 and more.
        {
            let l0 = luma(col);
            let g0 = clamp((col.g - max(col.r, col.b)) / (l0 + 0.02) * 8.0, 0.0, 1.0);
            let l1 = 0.15 + 0.26 * max(l0 - 0.15, 0.0);
            let hi = max(col.r, max(col.g, col.b));
            // Browns between houses are stains, not soil: they may be stronger than the greys and still go.
            let own_sat = (hi - min(col.r, min(col.g, col.b))) / max(hi, 0.02);
            let hi3 = max(wide3.r, max(wide3.g, wide3.b));
            let built = 1.0 - smoothstep(0.30, 0.50, (hi3 - min(wide3.r, min(wide3.g, wide3.b))) / max(hi3, 0.02));
            let brown = smoothstep(0.0, 0.06, (col.r - col.g) / (l0 + 0.02)) * built;
            let dull = 1.0 - smoothstep(0.30 + 0.20 * brown, 0.48 + 0.32 * brown, own_sat);
            // Grass close up: one green with the photo's brightness, its blotches of colour are noise.
            let turf = near * smoothstep(-0.02, 0.05, (col.g - col.r) / (l0 + 0.02)) * smoothstep(0.25, 0.45, own_sat);
            col = mix(col, vec3<f32>(0.80, 1.12, 0.50) * l0, 0.65 * turf);
            let flat_ = 1.0 - smoothstep(0.05, 0.25, 1.0 - gn.y);
            let hard = dull * flat_ * (1.0 - g0) * (1.0 - coarse) * (1.0 - smoothstep(900.0, 3000.0, dist)) * smoothstep(0.06, 0.12, l0) * step(2.2, wp.y);
            // paving is grey: the photo's warm cast shows once it is no longer burnt out
            col = mix(col, vec3<f32>(l0) * vec3<f32>(1.0, 1.0, 0.985), 0.9 * hard);
            col *= mix(1.0, min(l1 / max(l0, 0.01), 1.0), (1.0 - g0) * step(2.2, wp.y) * (1.0 - smoothstep(1500.0, 6000.0, dist)));
        }
        var ortho = col;
        // Surface class from the orthophoto colour and the slope.
        let lum = luma(col);
        let mx = max(col.r, max(col.g, col.b));
        let mn = min(col.r, min(col.g, col.b));
        let sat = (mx - mn) / max(mx, 0.02);
        let slope = 1.0 - gn.y;
        let veg = smoothstep(0.06, 0.30, (col.g - max(col.r, col.b)) / (lum + 0.02));
        let rock = smoothstep(0.30, 0.55, slope) * (1.0 - 0.75 * veg);
        let sand = smoothstep(0.22, 0.42, lum) * smoothstep(0.04, 0.25, (col.r - col.b) / (lum + 0.02)) * (1.0 - veg) * (1.0 - smoothstep(0.05, 0.2, slope)) * (1.0 - coarse);
        let urban = (1.0 - veg) * (1.0 - sand) * (1.0 - rock) * (1.0 - smoothstep(0.15, 0.4, sat)) * smoothstep(0.05, 0.14, lum);
        let soil = clamp(1.0 - veg - rock - sand - urban, 0.0, 1.0);
        // Shadows of buildings and trees painted into the photo of a town: lift them towards paving,
        // the scene casts its own and black smudges round every house look like dirt.
        let chroma_g = (col.g - max(col.r, col.b)) / (lum + 0.02);
        // A shadow has bright ground around it; a dock, a channel or dark water does not, and by colour
        // alone the two overlap. So compare with the photo averaged over about 16 m.
        let wide = luma(wide3);
        let bright_around = smoothstep(1.5, 2.3, wide / (lum + 0.01));
        let shadow = (1.0 - smoothstep(0.035, 0.13, lum)) * (1.0 - smoothstep(-0.02, 0.10, chroma_g)) * step(1.5, wp.y) * bright_around * (1.0 - smoothstep(0.1, 0.3, slope)) * (1.0 - smoothstep(1500.0, 4000.0, dist));
        // On a lawn the shade is grass, on a square it is paving.
        let lawn = smoothstep(0.02, 0.14, (wide3.g - max(wide3.r, wide3.b)) / (wide + 0.02));
        col = mix(col, mix(vec3<f32>(0.155, 0.150, 0.142), min(wide3, vec3<f32>(0.20)) * vec3<f32>(0.80, 0.86, 0.74), lawn), shadow * 0.78);
        ortho = col;
        // Albedo modulation: keeps the photo's hue, adds the missing high frequencies.
        let amp = veg * 0.95 + rock * 1.1 + sand * 0.45 + urban * 0.30 + soil * 0.7;
        // Signed sum of octaves applied as an exposure offset (exp2), so the photo keeps its mean
        // brightness and bright patches are not bleached; the far octave is kept very low because
        // the orthophoto already carries that scale.
        var m = 0.0;
        m += (d0.r - 0.5) * 0.55 * f0 * amp;
        m += (d1.r - 0.5) * 0.50 * f1 * amp;
        m += (d2.g - 0.5) * 0.22 * f2 * amp;
        m += (d3.r - 0.5) * 0.06 * f3;
        col *= clamp(exp2(m * 1.4), 0.62, 1.38);
        // Vegetation: patchy yellow-green / dark green variation, like mown and unmown grass.
        let tint = (d2.r - 0.5) * 0.5 * f2 + (d1.g - 0.5) * 0.45 * f1;
        col = mix(col, col * vec3<f32>(1.0 + 0.40 * tint, 1.0 + 0.15 * tint, 1.0 - 0.40 * tint), veg);
        // Rock: pull steep, bare ground towards grey strata.
        let strata = 0.5 + 0.5 * sin(wp.y * 2.3 + d2.r * 9.0);
        col = mix(col, vec3<f32>(lum) * vec3<f32>(1.04, 1.0, 0.94) * (0.8 + 0.4 * strata), rock * 0.55 * f2);
        // Detail normal.
        let nd = (d0.ba - 0.5) * 1.3 * f0 + (d1.ba - 0.5) * 1.1 * f1 + (d2.ba - 0.5) * 0.6 * f2;
        let ns = veg * 0.9 + rock * 1.8 + sand * 0.5 + urban * 0.35 + soil * 0.8;
        N = normalize(N + vec3<f32>(nd.x, 0.0, nd.y) * ns * 2.0);
        rough = veg * 0.86 + rock * 0.78 + sand * 0.92 + urban * 0.72 + soil * 0.9;
        if (sp.wind.w > 0.5) {
            // Photographic layers by class. The orthophoto stays the base colour; the layer
            // contributes its texture relative to its own mean, and close to the camera a
            // share of its true colour, so that the ground does not turn into a blurred photo.
            let fm = 1.0 - smoothstep(120.0, 900.0, dist);
            if (fm > 0.003) {
                let gx = dpdx_xz;
                let gy = dpdy_xz;
                let dark = 1.0 - smoothstep(0.06, 0.14, lum);
                let w_forest = veg * dark;
                let w_grass = veg * (1.0 - dark) * (1.0 - smoothstep(0.15, 0.35, slope));
                let w_grock = veg * (1.0 - dark) * smoothstep(0.15, 0.35, slope);
                var rel = vec3<f32>(0.0);
                var alb = vec3<f32>(0.0);
                var rg = 0.0;
                var nn = vec2<f32>(0.0);
                var wsum = 0.0;
                if (w_grass > 0.01) { let l = layer(L_GRASS, wp.xz, gx, gy); rel += l.rel * w_grass; alb += l.alb * vec3<f32>(0.76, 1.02, 0.62) * w_grass; rg += l.rough * w_grass; nn += l.n * w_grass; wsum += w_grass; }
                if (w_forest > 0.01) { let l = layer(L_FOREST, wp.xz, gx, gy); rel += l.rel * w_forest; alb += l.alb * w_forest; rg += l.rough * w_forest; nn += l.n * w_forest; wsum += w_forest; }
                if (w_grock > 0.01) { let l = layer(L_GRASS_ROCK, wp.xz, gx, gy); rel += l.rel * w_grock; alb += l.alb * w_grock; rg += l.rough * w_grock; nn += l.n * w_grock; wsum += w_grock; }
                if (rock > 0.01) { let l = layer(L_ROCK, wp.xz + wp.yy * 0.7, gx, gy); rel += l.rel * rock; alb += l.alb * rock; rg += l.rough * rock; nn += l.n * rock; wsum += rock; }
                // Bright warm ground away from the beach is gravel, not sand.
                let w_gravel = sand * smoothstep(2.4, 3.6, wp.y);
                let w_sand = sand - w_gravel;
                if (w_gravel > 0.01) { let l = layer(L_GRAVEL, wp.xz, gx, gy); rel += l.rel * w_gravel; alb += mix(l.alb, vec3<f32>(luma(l.alb)), 0.6) * w_gravel; rg += l.rough * w_gravel; nn += l.n * w_gravel; wsum += w_gravel; }
                if (w_sand > 0.01) { let l = layer(L_SAND, wp.xz, gx, gy); rel += l.rel * w_sand; alb += l.alb * w_sand; rg += l.rough * w_sand; nn += l.n * w_sand; wsum += w_sand; }
                // the land cover does not tell setts from tarmac or gravel: fine tarmac grain
                if (urban > 0.01) { let l = layer(L_ROAD, wp.xz, gx, gy); rel += mix(vec3<f32>(1.0), l.rel, 0.7) * urban; alb += vec3<f32>(luma(l.alb)) * urban; rg += l.rough * urban; nn += l.n * urban * 0.7; wsum += urban; }
                if (soil > 0.01) { let l = layer(L_FARM, wp.xz, gx, gy); rel += l.rel * soil;
                    // What is left over between grass and paving is worn turf or dust, not red plough land.
                    let worn = smoothstep(-0.06, 0.04, (ortho.g - ortho.r) / (luma(ortho) + 0.02));
                    alb += mix(mix(l.alb, vec3<f32>(luma(l.alb)) * vec3<f32>(1.10, 1.0, 0.86), 0.75), luma(l.alb) * vec3<f32>(0.84, 1.10, 0.54), worn) * soil; rg += l.rough * soil; nn += l.n * soil; wsum += soil; }
                if (wsum > 0.01) {
                    rel /= wsum; alb /= wsum; rg /= wsum; nn /= wsum;
                    let k = fm * min(wsum, 1.0);
                    let close_k = (1.0 - smoothstep(15.0, 220.0, dist)) * k;
                    // Keep the photo's brightness, take up to half of the layer's own colour up close.
                    // The relative texture is limited so that a bright texel cannot bleach the photo, and
                    // it is renormalised to the photo's own luminance.
                    let relc = clamp(rel, vec3<f32>(0.55), vec3<f32>(1.5));
                    let photo = ortho * mix(vec3<f32>(1.0), relc, k);
                    let hard = near * (0.35 + 0.65 * urban);
                    let own = alb * (luma(ortho) / max(luma(alb), 0.02)) * clamp(luma(relc), 0.7, 1.3);
                    col = mix(col, mix(photo, own, mix(0.45, 0.80, hard) * close_k), k * (1.0 - 0.6 * urban * (1.0 - near)));
                    N = normalize(N + vec3<f32>(nn.x, 0.0, -nn.y) * 1.3 * k);
                    rough = mix(rough, rg, k);
                }
            }
        }
        // Towns at night: faint light in yards and squares; the street lamps are lamps.wesl.
        if (night > 0.01 && wp.y > 1.5) {
            let town = smoothstep(0.45, 0.8, urban) * (1.0 - smoothstep(0.1, 0.3, slope));
            if (town > 0.01) {
                emissive += street_lamps(wp.xz, max(length(dpdx_xz), length(dpdy_xz))) * (ortho + vec3<f32>(0.06)) * 0.9 * town * night;
                emissive_exposure = 0.0;
            }
        }
        // Wet ground just above the water line.
        let shore = (1.0 - smoothstep(0.25, 1.6, wp.y)) * (1.0 - smoothstep(0.02, 0.15, slope)) * (1.0 - veg) * f2;
        col *= mix(1.0, 0.62, shore);
        rough = mix(rough, 0.28, shore * 0.85);
    } else if (strength > 0.0 && mode < 1.5) {
        // ---------------- facade ----------------
        @if(VERTEX_UVS_B)
        if (sp.wind.w > 0.5) {
            let r = facade(wp, gn, pbr_input.V, in.uv, dpdx(in.uv), dpdy(in.uv), in.uv_b, in.color.rgb, in.color.a * 32.0, dist, sp.cloud_sun.xyz, night);
            col = r.col;
            N = r.n;
            rough = r.rough;
            refl = vec3<f32>(r.refl);
            pbr_input.diffuse_occlusion = min(pbr_input.diffuse_occlusion, vec3<f32>(r.ao));
            emissive += r.emissive;
            emissive_exposure = 0.0;
        }
    } else if (strength > 0.0 && mode < 2.5) {
        // ---------------- roof ----------------
        let pitched = smoothstep(0.015, 0.04, 1.0 - gn.y);
        let t = normalize(cross(gn, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
        let run = sqrt(max(1.0 - gn.y * gn.y, 1e-4));
        let tu = dot(wp, t) / 0.25;
        let tv = wp.y / (0.40 * run);
        let w = fwidth(vec2<f32>(tu, tv));
        let d1 = textureSample(detail_tex, detail_smp, wp.xz / 2.0);
        let d2 = textureSample(detail_tex, detail_smp, wp.xz / 16.0 + vec2<f32>(0.4, 0.2));
        let lod = 1.0 - smoothstep(0.25, 0.7, max(w.x, w.y));
        let fn_ = 1.0 - smoothstep(40.0, 300.0, dist);
        // Clay tiles: rounded courses along the slope, overlapping rows, per-tile colour.
        let row = floor(tv);
        let fu = fract(tu + 0.5 * (row - 2.0 * floor(row * 0.5)));
        let fv = fract(tv);
        let tile = h21(vec2<f32>(floor(tu + 0.5 * (row - 2.0 * floor(row * 0.5))), row));
        var tcol = col * (0.80 + 0.40 * tile) * mix(vec3<f32>(1.0), vec3<f32>(1.08, 0.96, 0.88), tile);
        tcol *= 0.72 + 0.28 * sin(fu * 3.1416);
        tcol *= 1.0 - 0.45 * smoothstep(0.78, 1.0, fv);
        // Weathering: lichen and dirt in patches.
        let moss = smoothstep(0.55, 0.8, d2.r);
        tcol = mix(tcol, tcol * vec3<f32>(0.62, 0.66, 0.52), moss * 0.6);
        let far_t = col * (0.92 + 0.16 * d2.g) * mix(1.0, 0.8, moss * 0.6);
        let tiles = mix(far_t, tcol, lod);
        // Flat roofs: gravel or membrane with stains and ponding marks.
        let flatc = col * (0.86 + 0.20 * d1.r * fn_ + 0.16 * (d2.g - 0.5)) * mix(1.0, 0.78, smoothstep(0.6, 0.85, d2.r));
        col = mix(flatc, tiles, pitched);
        var roof_n = vec2<f32>(0.0);
        var roof_r = mix(0.93, 0.82, pitched);
        var have = 0.0;
        if (sp.wind.w > 0.5) {
            // Clay tiles on pitched roofs (metal sheet when the roof colour is grey), roofing felt
            // and gravel on flat ones. The layer keeps the roof colour chosen for the building.
            let base_c = pbr_input.material.base_color.rgb;
            let grey = 1.0 - smoothstep(0.08, 0.25, (max(base_c.r, max(base_c.g, base_c.b)) - min(base_c.r, min(base_c.g, base_c.b))) / max(luma(base_c), 0.02));
            let pr = vec2<f32>(dot(wp, t), wp.y / run);
            let pf = wp.xz;
            var li = L_ROOF_GREY;
            var pm = pf;
            if (pitched > 0.5) { pm = pr; li = L_ROOF_CLAY; if (grey > 0.5) { li = L_ROOF_METAL; } }
            let gxr = mix(dpdx(pf), dpdx(pr), step(0.5, pitched));
            let gyr = mix(dpdy(pf), dpdy(pr), step(0.5, pitched));
            let l = layer(li, pm, gxr, gyr);
            let fr = 1.0 - smoothstep(200.0, 1200.0, dist);
            let far_c = base_c * (0.92 + 0.16 * d2.g) * mix(1.0, 0.8, moss * 0.6);
            col = mix(far_c, base_c * mix(vec3<f32>(luma(l.rel)), l.rel, 0.35) * mix(1.0, 0.75, moss * 0.6 * pitched), fr);
            roof_n = l.n * fr;
            roof_r = mix(roof_r, l.rough, fr);
            have = 1.0;
        }
        let ridge = cos(fu * 6.2832) * 0.55 * lod * pitched * (1.0 - have);
        let up_slope = normalize(cross(t, gn));
        @if(VERTEX_COLORS)
        if (sp.cfg.y > 0.5 && in.color.a > 0.004) {
            // Photographed roof. The colour is the part's own albedo (haze and shadow already taken out by
            // the GIS stage); the orthophoto adds what changes inside the part: stains, repairs, skylights.
            // Its cast shadows are lifted, because the scene casts its own.
            let ph = pbr_input.material.base_color.rgb / max(in.color.rgb, vec3<f32>(0.004));
            let q = luma(ph) / in.color.a;
            let lifted = mix(q, 0.86, 1.0 - smoothstep(0.35, 0.70, q));
            let g = clamp(luma(col) / max(luma(pbr_input.material.base_color.rgb), 0.004), 0.5, 1.5);
            col = in.color.rgb * clamp(lifted, 0.55, 1.5) * mix(1.0, g, 1.0 - smoothstep(250.0, 900.0, dist));
        }
        N = normalize(N - t * ridge + (t * roof_n.x + up_slope * roof_n.y) * 1.3 + vec3<f32>(d1.b - 0.5, 0.0, d1.a - 0.5) * 0.5 * fn_ * (1.0 - pitched) * (1.0 - have));
        rough = roof_r;
    } else if (strength > 0.0 && mode < 3.5) {
        // ---------------- foliage ----------------
        let q = wp.xz + vec2<f32>(wp.y * 0.61, wp.y * 0.37);
        let sway = sp.wind.xy * globals.time * (0.05 + 0.02 * sp.wind.z);
        let d0 = textureSample(detail_tex, detail_smp, q / 1.0 + sway);
        let d1 = textureSample(detail_tex, detail_smp, q / 8.0 + sway * 0.25);
        let f0 = 1.0 - smoothstep(30.0, 220.0, dist);
        let f1 = 1.0 - smoothstep(300.0, 2500.0, dist);
        // Clumps of leaves: light tops, dark gaps between them.
        let clump = (d1.r - 0.5) * f1 + (d0.r - 0.5) * 0.9 * f0;
        col *= max(1.0 + 1.1 * clump, 0.3);
        col = mix(col, col * vec3<f32>(1.18, 1.10, 0.72), clamp((d1.g - 0.45) * 1.6, 0.0, 1.0) * f1 * 0.6);
        let gap = smoothstep(0.30, 0.12, d0.g) * f0;
        col *= 1.0 - 0.55 * gap;
        let nd = (d0.ba - 0.5) * 1.4 * f0 + (d1.ba - 0.5) * 0.9 * f1;
        N = normalize(N + vec3<f32>(nd.x, (d0.r - 0.5) * 0.6 * f0, nd.y) * 1.6);
        rough = 0.72 + 0.2 * d0.g;
        if (sp.wind.w > 0.5) {
            // Trunks (brown vertex colour) get bark.
            let base_c = pbr_input.material.base_color.rgb;
            let trunk = smoothstep(0.0, 0.04, base_c.r - base_c.g) * f0;
            let pb = vec2<f32>(wp.x + wp.z, wp.y);
            let l = layer(L_BARK, pb, dpdx(pb), dpdy(pb));
            col = mix(col, base_c * l.rel, trunk);
            rough = mix(rough, l.rough, trunk);
        }
        // Leaf cards near the camera. The atlas holds brightness, tilt of the leaf and coverage
        // (tools/assets/bake_leaves.py); its last cell is for everything that is not a card. The sample
        // stays outside the test: only the material may steer it, not the pixel.
        @if(VERTEX_COLORS)
        if (sp.cfg.y > 0.5) {
            let t = textureSample(pbr_bindings::base_color_texture, pbr_bindings::base_color_sampler, in.uv);
            if (!(in.uv.x > 0.75 && in.uv.y > 0.5)) {
                // Lit from both sides and full of glints: brighter than a flat sheet of the same colour.
                col = in.color.rgb * t.r * 3.3;
                // Young, sunlit leaves are yellower, the ones behind bluish.
                col *= mix(vec3<f32>(0.90, 0.98, 1.08), vec3<f32>(1.14, 1.05, 0.74), smoothstep(0.25, 0.75, t.r));
                let tilt = (t.gb - vec2<f32>(0.5)) * 1.7 * (1.0 - 0.6 * smoothstep(80.0, 350.0, dist));
                N = normalize(gn + vec3<f32>(tilt.x, 0.35 * (tilt.x + tilt.y), tilt.y));
                rough = 0.58;
                refl = vec3<f32>(0.30);
                // Light through the leaves.
                pbr_input.material.diffuse_transmission = 0.34;
                // The shade inside a crown is full of light: look it up a little nearer to the sun.
                pbr_input.world_position = vec4<f32>(wp + sp.cloud_sun.xyz * 0.9, 1.0);
            } else {
                // The picture is already in the base colour, and its solid cell is 0.5: undo it.
                col /= 0.502;
            }
        }
    } else if (strength > 0.0 && mode < 4.5) {
        // ---------------- pavement ----------------
        let d0 = textureSample(detail_tex, detail_smp, wp.xz / 0.25);
        let d1 = textureSample(detail_tex, detail_smp, wp.xz / 2.0 + vec2<f32>(0.13, 0.57));
        let d2 = textureSample(detail_tex, detail_smp, wp.xz / 16.0 + vec2<f32>(0.77, 0.29));
        let f0 = 1.0 - smoothstep(4.0, 35.0, dist);
        let f1 = 1.0 - smoothstep(30.0, 260.0, dist);
        let f2 = 1.0 - smoothstep(250.0, 2500.0, dist);
        let lum = luma(col);
        let foot = sp.cfg.y > 2.5 && sp.cfg.y < 3.5 && in.uv.x > 2.0;   // slab_uv() in roads.rs
        let paint = select(smoothstep(0.30, 0.55, lum), 0.0, foot);
        let base = col;
        // Aggregate grain, laid patches, sealed cracks.
        col *= 1.0 + (d0.r - 0.5) * 0.55 * f0 * (1.0 - 0.5 * paint) + (d1.g - 0.5) * 0.22 * f1 + (d2.r - 0.5) * 0.20 * f2;
        let crack = select((1.0 - smoothstep(0.004, 0.022, abs(d1.r - 0.5))) * smoothstep(0.45, 0.6, d2.g) * f1, 0.0, foot);
        col = mix(col, col * 0.45, crack * (1.0 - paint) * 0.8);
        // Slabs of 0.4 m, laid along the street; the joints fade before they are thinner than a pixel.
        let sm = vec2<f32>(in.uv.x - 4.0, in.uv.y) * 10.0 / 0.4;
        let sw = max(fwidth(sm.x), fwidth(sm.y));
        if (foot) {
            let g = min(fract(sm), 1.0 - fract(sm));
            let joint = 1.0 - smoothstep(0.02, 0.02 + max(sw, 0.02), min(g.x, g.y));
            let k = 1.0 - smoothstep(0.15, 0.6, sw);
            col *= (1.0 + (h21(floor(sm)) - 0.5) * 0.16 * k) * (1.0 - 0.42 * joint * k);
        }
        // Paint wears through where the aggregate stands proud.
        let wear = smoothstep(0.52, 0.80, d1.r * 0.6 + d0.g * 0.4) * (0.35 + 0.65 * smoothstep(0.4, 0.7, d2.r));
        col = mix(col, base * 0.22 + vec3<f32>(0.012), paint * wear * max(f1, 0.35) * 0.75);
        let nd = (d0.ba - 0.5) * 0.9 * f0 + (d1.ba - 0.5) * 0.35 * f1;
        N = normalize(N + vec3<f32>(nd.x, 0.0, nd.y) * 1.2);
        rough = clamp(rough + (d2.g - 0.5) * 0.25 - paint * 0.12, 0.55, 0.98);
        let lamp_px = max(length(dpdx(wp.xz)), length(dpdy(wp.xz)));
        if (night > 0.01 && sp.cfg.y > 2.5) {
            // Lit roads.
            emissive += street_lamps(wp.xz, lamp_px) * (base + vec3<f32>(0.05)) * 0.7 * night;
            emissive_exposure = 0.0;
        }
        if (sp.wind.w > 0.5) {
            var li = L_RUNWAY;
            if (sp.cfg.y > 3.5) { li = L_PAVING; } else if (foot) { li = L_CONCRETE; } else if (sp.cfg.y > 2.5) { li = L_ROAD; } else if (sp.cfg.y > 0.5 && sp.cfg.y < 1.5) { li = L_CONCRETE; }
            let l = layer(li, wp.xz, dpdx(wp.xz), dpdy(wp.xz));
            let fp = (1.0 - smoothstep(80.0, 700.0, dist)) * smoothstep(0.3, 0.7, gn.y);   // not on kerb faces
            // Asphalt texture under everything; paint keeps its colour but lets the aggregate show through where worn.
            if (sp.cfg.y > 2.5 && sp.cfg.y < 3.5 && !foot) {
                // Wheel tracks polished lighter, oil and grit in the middle and along the kerb.
                let x = abs(in.uv.x - 0.5) * 2.0;
                let track = exp(-pow((x - 0.48) / 0.16, 2.0));
                col *= 1.0 + (0.14 * track - 0.20 * smoothstep(0.80, 1.0, x)) * (1.0 - paint) * f2;
            }
            let surf = col * mix(vec3<f32>(1.0), l.rel, fp) * (1.0 + (d2.r - 0.5) * 0.20 * f2);
            let under = l.alb * 0.8;
            col = mix(surf, mix(surf, under, wear * 0.8 * fp), paint);
            col = mix(col, col * 0.45, crack * (1.0 - paint) * 0.5);
            N = normalize(pbr_input.N + vec3<f32>(l.n.x, 0.0, -l.n.y) * 1.2 * fp);
            rough = mix(rough, clamp(l.rough - paint * 0.15, 0.3, 1.0), fp);
        }
    }

    if (snow > 0.0) {
        col = mix(col, vec3<f32>(0.80, 0.84, 0.90), snow);
        rough = mix(rough, 0.75, snow);
        N = normalize(mix(N, gn, snow * 0.6));
    }

    pbr_input.material.base_color = vec4<f32>(col, pbr_input.material.base_color.a);
    pbr_input.material.perceptual_roughness = rough;
    pbr_input.material.reflectance = refl;
    pbr_input.material.emissive = vec4<f32>(emissive, emissive_exposure);
    pbr_input.N = N;

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    // Cloud shadows: remove most of the direct sun, keep the sky light and what the bright clouds
    // around send back. Slightly cool, and never so deep that a town at noon turns to dusk.
    let cs = cloud_shadow(wp);
    if (cs > 0.0) {
        out.color = vec4<f32>(out.color.rgb * mix(vec3<f32>(1.0), vec3<f32>(0.56, 0.59, 0.64), cs), out.color.a);
    }
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
