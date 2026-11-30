# Geometry and materials from the Hikari studio logo demo.
module StudioLogo

using GeometryBasics, LinearAlgebra, Hikari
using Hikari.TextureNodes

sphere_mesh(center, r; n = 256) = normal_mesh(Tessellation(Sphere(Point3f(center), Float32(r)), n))

function dot_centers(; radius = 1.0, gap = 0.35)
    rho = (2 + gap) * radius / sqrt(3)
    return map(a -> Point3f(rho * cosd(a), rho * sind(a), radius), (90, 210, 330))
end

# A photo studio's cove: a floor that bends up into a back wall, extruded along x.
function cove(; width = 60, front = -30, back = 5, radius = 5, height = 20, n = 64)
    profile = [(Float32(front), 0f0), (Float32(back), 0f0)]
    for i in 1:n
        a = (π / 2) * i / n
        push!(profile, (Float32(back + radius * sin(a)), Float32(radius * (1 - cos(a)))))
    end
    push!(profile, (Float32(back + radius), Float32(height)))
    positions = Point3f[]
    for (y, z) in profile
        push!(positions, Point3f(-width / 2, y, z), Point3f(width / 2, y, z))
    end
    faces = GLTriangleFace[]
    for i in 0:length(profile) - 2
        a, b, c, d = 2i + 1, 2i + 2, 2i + 3, 2i + 4
        push!(faces, GLTriangleFace(a, b, c), GLTriangleFace(b, d, c))
    end
    return normal_mesh(GeometryBasics.Mesh(positions, faces))
end

# An emitting rectangle centred at `c`, spanned by `u` and `v` (full lengths).
function panel(c, u, v)
    c, u, v = Point3f(c), Vec3f(u), Vec3f(v)
    positions = [c - u / 2 - v / 2, c + u / 2 - v / 2, c + u / 2 + v / 2, c - u / 2 + v / 2]
    return normal_mesh(GeometryBasics.Mesh(positions, [GLTriangleFace(1, 2, 3), GLTriangleFace(1, 3, 4)]))
end

linear(c) = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055)^2.4
julia(hex::UInt32) = map(linear, (((hex >> 16) & 0xff) / 255, ((hex >> 8) & 0xff) / 255, (hex & 0xff) / 255))

function studio_materials(; facets = 4, facet_depth = 0.035, crack_scale = 3.5, glow = 12, dispersion = 0)
    p = xyz()
    green = Hikari.Glass(base_color = (0.35, 0.95, 0.4), ior = 1.5, transmission_dispersion_scale = dispersion,
                         normal = bump(voronoi(p; scale = facets); distance = facet_depth))
    cracks = voronoi(p; scale = crack_scale, feature = :distance_to_edge)
    red = Hikari.Principled(base_color = (0.05, 0.035, 0.03), roughness = 0.7,
                            normal = bump(noise(p; scale = 10, detail = 6).fac; distance = 0.03),
                            emission_color = (1.0, 0.12, 0.05),
                            emission_strength = glow * (1 - smoothstep(0.0, 0.07, cracks)))
    flakes = voronoi(p; scale = 220).color
    purple = Hikari.Principled(base_color = julia(0x9558B2), metallic = 0.85, roughness = 0.32,
                               normal = normalize(normal() + 0.3 * (flakes - 0.5)),
                               coat_weight = 1, coat_roughness = 0.02, coat_normal = normal())
    return (green, red, purple)
end

function light_panels!(world)
    for (center, u, v, color, strength) in (
        ((0, 2.5, 9), (10, 0, 0), (0, 6, 0), (1, 0.97, 0.92), 2f0),
        ((-7.5, 0.5, 3.5), (0, 3, 0), (0, 0, 6), (0.85, 0.9, 1), 10f0),
        ((7.5, 1.5, 3), (0, 2, 0), (0, 0, 5), (0.75, 0.85, 1), 6f0),
    )
        push!(world, panel(center, u, v), Hikari.Emission(; color, strength, two_sided=true))
    end
    return world
end

function scene(device)
    world = Hikari.Scene(; backend=device, hw_accel=false)
    roughness = map_range(xyz().z, 0.0, 2.5, 0.12, 0.85)
    push!(world, cove(), Hikari.Principled(; base_color=(0.08, 0.08, 0.09), roughness))
    for (center, material) in zip(dot_centers(; gap=0.45), studio_materials(; glow=6, dispersion=1))
        push!(world, sphere_mesh(center, 1; n=24), material)
    end
    light_panels!(world)
    push!(world, sphere_mesh(Point3f(0, 4.5, 0.6), 0.3; n=24),
          Hikari.Emission(color=(1, 0.95, 0.85), strength=900f0))
    Hikari.sync!(world)
    return world
end

end
