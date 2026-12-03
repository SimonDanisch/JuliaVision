using ElectronCall, Mantle, Bonito

function smoke_hikari_scenes(url)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(;
        additional_electron_args=[ext.electron_args(); "--disable-gpu-shader-disk-cache"])
    try
        win = ElectronCall.Window(app, url; width=460, height=880)
        js = """
            (async () => {
                const picker = document.querySelector('[data-hikari-scene]');
                const card = picker.closest('article');
                const poster = card.querySelector('img');
                const canvas = card.querySelector('canvas');
                const detail = card.querySelector('p[data-detail]');
                const resources = card.querySelector('p[data-resources]');
                const stop = card.querySelector('[data-toggle]');
                const status = () => card.querySelector('[role=status]').textContent;
                const pause = () => new Promise(resolve => setTimeout(resolve, 70));
                let compilations = 0;
                for (const method of ['createComputePipeline', 'createComputePipelineAsync']) {
                    const compile = GPUDevice.prototype[method];
                    GPUDevice.prototype[method] = function (...args) {
                        compilations++;
                        return compile.apply(this, args);
                    };
                }
                const presets = Array.from(picker.options, option => option.value);
                if (presets.length < 2) throw new Error('Expected a captured scene preset');
                const viewport = card.querySelector('.hikari-image');
                const width = viewport.clientWidth, height = viewport.clientHeight;
                const frames = [];
                const estimates = [];
                const timings = [];
                for (const manifest of presets) {
                    picker.value = manifest;
                    const id = manifest.replace('.json', '');
                    const {steps} = await fetch(manifest).then(response => response.json());
                    const firstDenoise = steps.find(step => step.name === 'camera').args.initial_samples;
                    picker.dispatchEvent(new Event('change', {bubbles:true}));
                    await poster.decode();
                    if (poster.hidden || !canvas.hidden || !poster.src.includes(id + '.png?')) {
                        throw new Error('Wrong preview for ' + id);
                    }
                    if (poster.naturalWidth !== 512 || poster.naturalHeight !== 512 ||
                        viewport.clientWidth !== width || viewport.clientHeight !== height) {
                        throw new Error(id + ' changes the shared viewport');
                    }
                    const {detail: description, resources: estimate} = picker.selectedOptions[0].dataset;
                    if (detail.textContent !== description || resources.textContent !== estimate || !estimate.includes('GPU heap')) {
                        throw new Error('Wrong description or resource estimate for ' + id);
                    }
                    const compiledBeforeStart = compilations;
                    estimates.push(estimate);
                    const start = performance.now();
                    const stages = new Map();
                    const watch = new MutationObserver(() => {
                        if (!stages.has(status())) stages.set(status(), performance.now() - start);
                    });
                    watch.observe(card.querySelector('[role=status]'), {childList:true, subtree:true});
                    stop.click();
                    if (!picker.disabled) throw new Error('Scene selection must wait for Stop');
                    const end = Date.now() + (id === 'hikari-maelstrom' ? 600_000 : 180_000);
                    const progressive = firstDenoise + 10;
                    while (stop.dataset.running === 'true' && (parseInt(status()) || 0) < progressive && Date.now() < end) await pause();
                    watch.disconnect();
                    if ((parseInt(status()) || 0) < progressive || canvas.hidden ||
                        canvas.width !== 512 || canvas.height !== 512 ||
                        viewport.clientWidth !== width || viewport.clientHeight !== height) {
                        throw new Error(id + ' failed to render: ' + status());
                    }
                    for (const samples of [1, firstDenoise]) {
                        if (!stages.has(samples + ' samples per pixel'))
                            throw new Error(id + ' missed the ' + samples + '-sample frame');
                    }
                    timings.push([id, stages.get('1 samples per pixel'), stages.get(firstDenoise + ' samples per pixel')]);
                    frames.push(canvas.toDataURL());
                    if (id === 'hikari-breeze' || id === 'hikari-maelstrom') {
                        viewport.dispatchEvent(new WheelEvent('wheel', {deltaY:160, cancelable:true}));
                        const moveEnd = Date.now() + 30000;
                        while (status() !== '1 samples per pixel' && Date.now() < moveEnd) await pause();
                        if (status() !== '1 samples per pixel' || canvas.toDataURL() === frames.at(-1))
                            throw new Error(id + ' did not respond to zoom');
                    }
                    stop.click();
                    const stopEnd = Date.now() + 15000;
                    while (picker.disabled && Date.now() < stopEnd) await pause();
                    if (picker.disabled || status() !== 'Stopped') throw new Error(id + ' did not stop');
                    if (frames.length > 1 && compilations !== compiledBeforeStart) {
                        throw new Error(id + ' compiled additional shaders during a scene switch');
                    }
                }
                return [frames.length, new Set(frames).size, new Set(estimates).size, timings];
            })()
        """
        result = ElectronCall.@js win js
        @assert result[1] >= 2 && result[1] == result[2] == result[3]
        println("All $(result[1]) Hikari scenes switched, rendered distinct 512 × 512 frames, and stopped")
        for (id, first_frame, denoised_frame) in result[4]
            println(id, " first=", round(first_frame / 1000; digits=2),
                    " s, denoised=", round(denoised_frame / 1000; digits=2), " s")
        end
    finally
        close(app)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the served demo URL")
    smoke_hikari_scenes(only(ARGS))
end
