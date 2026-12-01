using Bonito, ElectronCall, Mantle, Base64
function smoke_flux(url, output; archives=false, profile_root=tempdir())
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    args = withenv("TMPDIR" => profile_root) do
        ext.electron_args()
    end
    profile = split(only(filter(arg -> startswith(arg, "--user-data-dir="), args)), "="; limit=2)[2]
    app = nothing
    try
        app = ElectronCall.Application(; additional_electron_args=args)
        win = ElectronCall.Window(app, url; width=850, height=800)
        evaluate(js) = ElectronCall.@js win js
        @assert evaluate(raw"""
            (() => {
                const card = document.querySelector('[data-manifest="flux-klein.json"]');
                const button = card.querySelector("[data-toggle]");
                const status = card.querySelector("[role=status]");
                const prompt = card.querySelector("[data-text-prompt]");
                const stages = new Set();
                const fetchOriginal = window.fetch;
                let weightRequests = 0;
                const archiveURLs = new Set();
                window.fetch = (url, options) => {
                    if (String(url).endsWith(".tar.gz")) {
                        archiveURLs.add(String(url));
                        weightRequests++;
                    } else if (new Headers(options?.headers).has("Range")) {
                        weightRequests++;
                    }
                    return fetchOriginal(url, options);
                };
                new MutationObserver(records => {
                    for (const record of records) {
                        for (const node of record.addedNodes) stages.add(node.textContent);
                    }
                }).observe(status, { childList: true });
                window.fluxTest = {
                    button, status, prompt, stages, canvas: card.querySelector("canvas"),
                    countWeights: () => weightRequests,
                    countArchives: () => archiveURLs.size,
                    resetWeights: () => { weightRequests = 0; archiveURLs.clear(); },
                };
                return !card.querySelector('input[type="file"]');
            })()
        """)
        status() = evaluate("fluxTest.status.textContent")
        stopped() = evaluate("fluxTest.button.dataset.running === 'false'")
        start() = evaluate("fluxTest.button.click(); true")
        start()
        @assert timedwait(() -> evaluate("fluxTest.countWeights()") > 0,
                          45; pollint=0.1) == :ok status()
        start()
        @assert timedwait(stopped, 15; pollint=0.1) == :ok status()
        @assert status() == "Stopped" status()
        evaluate("fluxTest.resetWeights(); true")
        function generate()
            start()
            previous = ""
            result = timedwait(900; pollint=0.5) do
                current = status()
                if current != previous
                    println("FLUX browser: ", current)
                    flush(stdout)
                    previous = current
                end
                stopped()
            end
            @assert result == :ok status()
            @assert status() == "Complete" status()
            @assert evaluate("!fluxTest.canvas.hidden && fluxTest.canvas.width === 256 && fluxTest.canvas.height === 256")
            return base64decode(evaluate("fluxTest.canvas.toDataURL('image/png').split(',')[1]"))
        end
        first = generate()
        cold = evaluate("fluxTest.countWeights()")
        cold_archives = evaluate("fluxTest.countArchives()")
        evaluate("fluxTest.resetWeights(); true")
        evaluate("fluxTest.prompt.value = 'An aqua sailboat under an orange sky, flat vector illustration'; true")
        second = generate()
        warm = evaluate("fluxTest.countWeights()")
        @assert first != second "Changing the prompt left the generated image identical"
        @assert 0 < cold && warm < cold "The second prompt did not reuse cached weights"
        archives && @assert (cold_archives, warm) == (4, 0) "Expected four archived shards and a fully cached rerun"
        @assert evaluate(raw"""
            [...fluxTest.stages].some(stage => stage.startsWith("Encoding prompt")) &&
            fluxTest.stages.has("Denoising · 4 of 4") && fluxTest.stages.has("Decoding image…")
        """)
        mkpath(output)
        write(joinpath(output, "browser-fox.png"), first)
        write(joinpath(output, "browser-sailboat.png"), second)
        println("FLUX generated two distinct 256 × 256 images after an interrupted run. Weight requests were $cold on the first run and $warm on the second.")
    finally
        try
            if app !== nothing
                close(app)
                wait(app.proc)
            end
        finally
            rm(profile; recursive=true, force=true)
        end
    end
end
