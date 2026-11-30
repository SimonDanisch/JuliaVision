function blackhole_demo(film_dir, snapshot)
    # The film owns the plasma sampler and geodesic transport. Load them only
    # on the capture machine so neither the film nor its assets grow this repo.
    recipe = Module(gensym(:BlackholeFilm))
    Core.eval(recipe, :(using Makie, GeometryBasics, LinearAlgebra))
    Core.eval(recipe, :(import Hikari, Raycore))
    Core.eval(recipe, :(include(path) = Base.include(@__MODULE__, path)))
    Base.include(recipe, joinpath(film_dir, "common.jl"))
    Base.include(recipe, joinpath(film_dir, "spacetime.jl"))
    Core.eval(recipe, quote
        # This Hikari checkout's DDA helper already returns a RayMajorantIterator.
        Base.@propagate_inbounds function Hikari.create_majorant_iterator(
                medium::SpacetimeMedium, ::Hikari.RGBToSpectrumTable, ray::Raycore.Ray,
                t_max::Float32, ::Hikari.Wavelengths, ::Hikari.MajorantGrid)
            transform = medium.render_to_medium
            o = transform * Vec4f(ray.o..., 1f0)
            d = transform * Vec4f(ray.d..., 0f0)
            ray_o = Point3f(o[1], o[2], o[3])
            ray_d = Vec3f(d[1], d[2], d[3])
            t_enter, t_exit = Hikari.ray_bounds_intersect(ray_o, ray_d, medium.density_bounds)
            t_enter = max(t_enter, 0f0)
            t_exit = min(t_exit, t_max)
            t_enter >= t_exit && return Hikari.RayMajorantIterator(medium.majorant_grid)
            return Hikari.create_dda_iterator(medium.majorant_grid,
                medium.density_bounds, ray_o, ray_d, t_enter, t_exit, Hikari.SpectralRadiance(1f0))
        end
    end)
    return Base.invokelatest(blackhole_demo, recipe, snapshot, 18f0)
end

function blackhole_demo(recipe::Module, snapshot, radius)
    plasma = recipe.grmhd_plasma(; path=snapshot)
    cells = recipe.pack_cells(plasma)
    bounds = recipe.grmhd_pair_cells(plasma, plasma)
    grid = Hikari.MajorantGrid(recipe.majorant_voxels(bounds, 1f0, 0.5f0),
                              GeometryBasics.Vec{3,Int32}(size(bounds.absorption)...))
    medium = recipe.SpacetimeMedium(cells; plasma.theta, plasma.log_r0, plasma.dlog_r,
        plasma.phi0, plasma.dphi, emission_scale=12f0,
        bounds=Hikari.Bounds3(Point3f(-radius), Point3f(radius)),
        density_bounds=Hikari.Bounds3(Point3f(-plasma.extent), Point3f(plasma.extent)),
        deflection_padding=0.5f0, majorant_grid=grid)
    function scene(device)
        world = Hikari.Scene(; backend=device, hw_accel=false)
        push!(world, StudioLogo.sphere_mesh(Point3f(0), radius; n=48),
              Hikari.MediumInterface(Hikari.NullMaterial(); inside=medium))
        push!(world, StudioLogo.sphere_mesh(Point3f(0), 1f0; n=24),
              Hikari.Diffuse(color=(0f0, 0f0, 0f0)))
        Hikari.sync!(world)
        return world
    end
    eye = Point3f(32 .* (cosd(19) * cosd(-105), cosd(19) * sind(-105), sind(19)))
    run = (c, d) -> hikari(c, d; scene_builder=scene, eye, target=Point3f(0), fov=23f0,
                           min_eye_radius=radius + 0.25f0)
    return (; id="hikari-blackhole", memory=768<<20, run)
end
