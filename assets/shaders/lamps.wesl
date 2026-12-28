// Street lighting along the mapped streets (scenery/lamps.rs). Every lamp is two additive quads:
// the lantern, a sprite that never gets smaller than a pixel or so and dims instead, and the pool
// of light under it, which lies on the ground and lights the carriageway and the walls' feet.
import bevy_pbr::render::mesh_functions::{get_world_from_local, mesh_position_local_to_world};
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::position_world_to_clip;

struct LampParams {
    // x: how far the lamps are switched on 0..1, y: e-folding distance of the haze m
    cfg: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> p: LampParams;

struct In {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    // x: 0 lantern, 1 pool on the ground; y: radius m
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(5) color: vec4<f32>,
}

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) light: vec3<f32>,
    @location(2) kind: f32,
}

@vertex
fn vertex(v: In) -> Out {
    var o: Out;
    let wp = mesh_position_local_to_world(get_world_from_local(v.instance_index), vec4<f32>(v.position, 1.0)).xyz;
    var clip = position_world_to_clip(wp);
    let to = wp - view.world_position;
    let d = length(to);
    let haze = exp(-d / max(p.cfg.y, 500.0));
    o.uv = v.uv;
    o.kind = v.normal.x;
    if (v.normal.x < 0.5) {
        // metres to clip space at this distance, vertical; and the size of a pixel there
        let k = view.clip_from_view[1][1];
        let px = 2.0 * max(clip.w, 0.1) / (k * view.viewport.w);
        let r = max(v.normal.y, 1.7 * px);
        // Beyond the distance where it is a point the energy falls slower than the square: the eye
        // sees lights by contrast, and a town would otherwise go out at three kilometres.
        let dim = pow(v.normal.y / r, 0.75);
        clip.x += v.uv.x * r * view.clip_from_view[0][0];
        clip.y += v.uv.y * r * k;
        o.light = v.color.rgb * 8.0 * dim;
    } else {
        // the pool: seen from afar the lit street is thinner than a pixel and flickers, so fade it
        o.light = v.color.rgb * 0.34 * (1.0 - smoothstep(2500.0, 6000.0, d));
    }
    o.light *= haze * p.cfg.x;
    o.position = clip;
    return o;
}

@fragment
fn fragment(i: Out) -> @location(0) vec4<f32> {
    let r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) { discard; }
    var f = 0.0;
    if (i.kind < 0.5) {
        f = exp(-r2 * 14.0) + 0.07 * (1.0 - r2) * (1.0 - r2);
    } else {
        f = (1.0 - r2) * (1.0 - r2) / (1.0 + 5.0 * r2);
    }
    return vec4<f32>(i.light * f, 0.0);
}
