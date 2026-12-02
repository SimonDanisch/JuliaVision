using ElectronCall, Mantle, Bonito

function smoke_hikari_camera(url)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=ext.electron_args())
    try
        win = ElectronCall.Window(app, url; width=470, height=900)
        evaluate(js) = ElectronCall.@js win js
        evaluate("""
            var card = document.querySelector('[data-manifest="hikari.json"]');
            var surface = card.querySelector(".image");
            var statusLabel = card.querySelector("[role=status]");
            var reset = card.querySelector("[data-camera-reset]");
            var stopButton = card.querySelector("[data-toggle]");
            var canvas = card.querySelector("canvas");
            var cameraFrames = [];
            var builds = 0;
            const createPipeline = GPUDevice.prototype.createComputePipelineAsync;
            GPUDevice.prototype.createComputePipelineAsync = function (...args) {
                builds++;
                return createPipeline.apply(this, args);
            };
            new MutationObserver(() => {
                const samples = parseInt(statusLabel.textContent);
                if (statusLabel.textContent === 'Camera preview') {
                    cameraFrames.push({width: canvas.width, height: canvas.height});
                } else if (Number.isFinite(samples)) {
                    const bytes = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
                    cameraFrames.push({samples, bytes});
                }
            }).observe(statusLabel, {childList: true});
            card.querySelector("[data-toggle]").click();
            true
        """)
        status() = evaluate("statusLabel.textContent")
        waitfor(predicate, secs=30) =
            @assert timedwait(() -> evaluate(predicate) || evaluate("stopButton.dataset.running === 'false'"), secs; pollint=0.05) == :ok &&
                evaluate(predicate) status()
        waitfor("!reset.disabled && cameraFrames.some(f => f.samples >= 14)", 120)
        @assert evaluate("canvas.width === 512 && canvas.height === 512")
        builds = evaluate("builds")
        evaluate("var initial = cameraFrames.find(f => f.samples === 4).bytes; surface.scrollIntoView({block:'center'}); true")
        x, y = round.(Int, evaluate("""
            (() => { const r = surface.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()
        """))

        function input(event)
            ElectronCall.run(app, """
                require('electron').BrowserWindow.fromId($(win.id)).webContents.sendInputEvent($event);
                null
            """)
        end
        function drag(button, dx, dy)
            input("{type:'mouseMove', x:$x, y:$y}")
            input("{type:'mouseDown', button:'$button', x:$x, y:$y, clickCount:1}")
            input("{type:'mouseMove', button:'$button', x:$(x+dx÷2), y:$(y+dy÷2)}")
            input("{type:'mouseMove', button:'$button', x:$(x+dx), y:$(y+dy)}")
            input("{type:'mouseUp', button:'$button', x:$(x+dx), y:$(y+dy), clickCount:1}")
        end
        difference(a, b) = evaluate("""
            (() => {
                const a = $a, b = $b;
                return a.reduce((sum, v, i) => sum + Math.abs(v - b[i]), 0) / a.length;
            })()
        """)
        for (gesture, move) in (
            "orbit" => (() -> drag("left", 40, 12)),
            "pan" => (() -> drag("right", 30, -35)),
            "zoom" => (() -> input("{type:'mouseWheel', x:$x, y:$y, deltaY:-220}")),
        )
            evaluate("var previous = cameraFrames.at(-1).bytes; cameraFrames.length = 0; true")
            move()
            waitfor("cameraFrames.some(f => f.width === 128 && f.height === 128) && " *
                    "cameraFrames.some(f => f.samples === 1) && cameraFrames.some(f => f.samples === 4)")
            @assert evaluate("canvas.width === 512 && canvas.height === 512")
            @assert difference("previous", "cameraFrames.find(f => f.samples === 4).bytes") > 2 gesture
            println("Hikari ", gesture, " restarted at one sample and produced a different denoised view")
        end
        evaluate("cameraFrames.length = 0; reset.click(); true")
        waitfor("cameraFrames.some(f => f.samples === 4)")
        @assert difference("initial", "cameraFrames.find(f => f.samples === 4).bytes") < 1 "Reset should restore the initial view"
        @assert evaluate("builds") == builds "Camera movement should reuse the compiled pipelines"
        evaluate("stopButton.click(); true")
        @assert timedwait(() -> evaluate("stopButton.dataset.running === 'false' && reset.disabled && statusLabel.textContent === 'Stopped'"),
                          15; pollint=0.05) == :ok status()
        println("Hikari reset restored the original view, reused the pipelines, and stopped")
    finally
        close(app)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the served demo URL")
    smoke_hikari_camera(only(ARGS))
end
