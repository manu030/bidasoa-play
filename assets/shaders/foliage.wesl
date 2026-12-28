// Vertex stage of the near trees and hedges (scenery/plants.rs), for the main, depth and shadow passes.
// Each vertex carries the centre of its plant, so size and sway are decided plant by plant:
//   lobes shrink to a dark core and leaf cards grow over them inside `sp.cam.w` metres.
// The distance is measured from the camera in every pass (sp.cam), the shadow passes included.
// Beyond the leaf radius the only extra work is one distance.
@if(PREPASS_PIPELINE)
import bevy_pbr::prepass::io::{Vertex, VertexOutput, decompress_vertex};
@if(!PREPASS_PIPELINE)
import bevy_pbr::render::forward_io::{Vertex, VertexOutput, decompress_vertex};
import bevy_pbr::render::mesh_functions;
@if(PREPASS_PIPELINE)
import bevy_render::globals::Globals;
@if(!PREPASS_PIPELINE)
import bevy_pbr::render::mesh_view_bindings::globals;
import bevy_pbr::render::view_transformations::position_world_to_clip;

struct SurfaceParams {
    cfg: vec4<f32>,
    wind: vec4<f32>,
    cloud: vec4<f32>,
    cloud_o: vec4<f32>,
    cloud_sun: vec4<f32>,
    season: vec4<f32>,
    layers: array<vec4<f32>, 24>,
    // xyz camera (render space), w leaf radius m
    cam: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> sp: SurfaceParams;
@if(PREPASS_PIPELINE)
@group(0) @binding(1) var<uniform> globals: Globals;

// Offset by the wind at time `t`: the plant leans and swings as one, the leaves flutter on top.
fn sway(c: vec3<f32>, p: vec3<f32>, k: f32, leaf: f32, t: f32) -> vec3<f32> {
    let v = min(sp.wind.z, 22.0);
    let ph = dot(c.xz, vec2<f32>(0.071, 0.053));
    let gust = 0.55 + 0.45 * sin(t * 0.43 + dot(c.xz, sp.wind.xy) * -0.045);
    let amp = 0.012 * v * k * gust;
    let along = sp.wind.xy * amp * (1.0 + 0.6 * sin(t * 1.35 + ph));
    let across = vec2<f32>(-sp.wind.y, sp.wind.x) * amp * 0.45 * sin(t * 1.05 + ph * 1.7);
    let f = leaf * k * (0.010 + 0.0035 * v);
    let q = dot(p, vec3<f32>(2.1, 1.7, 2.6));
    return vec3<f32>(along.x + across.x, 0.0, along.y + across.y) + f * vec3<f32>(sin(t * 4.1 + q), sin(t * 5.3 + q * 1.3), sin(t * 3.7 + q * 0.7));
}

@vertex
fn vertex(raw: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let v = decompress_vertex(raw, raw.instance_index);
    let m = mesh_functions::get_world_from_local(raw.instance_index);
    let a = u32(v.uv_b.x);
    let b = u32(v.uv_b.y);
    let centre = vec3<f32>(f32(a >> 12u) / 8.0 - 256.0, f32(b >> 7u) / 4.0, f32(a & 4095u) / 8.0 - 256.0);
    let part = b & 3u;
    var p = v.position;
    let c = (m * vec4<f32>(centre, 1.0)).xyz;
    let R = sp.cam.w;
    let d = distance(c, sp.cam.xyz);
    var drift = vec3<f32>(0.0);
    var before = vec3<f32>(0.0);
    var core = 1.0;
    if (d < R * 1.08) {
        if (part == 1u) {
            let k = 1.0 - smoothstep(R * 0.78, R * 0.98, d);
            p = centre + (p - centre) * mix(vec3<f32>(1.0), vec3<f32>(0.46, 0.66, 0.46), k);
            core = 1.0 - 0.58 * k;
        } else if (part == 2u) {
            p = centre + (p - centre) * mix(0.55, 1.0, 1.0 - smoothstep(R * 0.93, R * 1.08, d));
        } else if (part == 3u && d < R * 0.95) {
            p = centre;
        }
        let k = f32((b >> 2u) & 31u) / 31.0;
        // fades out before the plant reaches the static ones further away
        let fade = 1.0 - smoothstep(R * 0.7, R, d);
        let w = (m * vec4<f32>(p, 1.0)).xyz;
        let leaf = select(0.0, 1.0, part == 2u);
        drift = sway(c, w, k, leaf, globals.time) * fade;
        before = sway(c, w, k, leaf, globals.time - globals.delta_time) * fade;
    } else if (part == 2u) {
        p = centre;   // no area, no fragments
    }

    out.world_position = m * vec4<f32>(p, 1.0) + vec4<f32>(drift, 0.0);
    out.position = position_world_to_clip(out.world_position.xyz);
@if(PREPASS_PIPELINE && UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
}
@if(VERTEX_UVS_A)
    out.uv = v.uv;
@if(VERTEX_UVS_B)
    out.uv_b = v.uv_b;
@if(VERTEX_COLORS)
    out.color = vec4<f32>(v.color.rgb * core, v.color.a);
@if(!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    out.world_normal = mesh_functions::mesh_normal_local_to_world(v.normal, raw.instance_index);
@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    out.previous_world_position = mesh_functions::get_previous_world_from_local(raw.instance_index) * vec4<f32>(p, 1.0) + vec4<f32>(before, 0.0);
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = raw.instance_index;
@if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(raw.instance_index, m[3]);
    return out;
}
