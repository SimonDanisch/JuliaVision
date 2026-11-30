using ElectronCall, Mantle, Bonito

function smoke_hikari_scenes(url)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=ext.electron_args())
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
                const presets = Array.from(picker.options, option => option.value);
                if (presets.length < 2) throw new Error('Expected a captured scene preset');
                const frames = [];
                const estimates = [];
                for (const manifest of presets) {
                    picker.value = manifest;
                    const id = manifest.replace('.json', '');
                    picker.dispatchEvent(new Event('change', {bubbles:true}));
                    await poster.decode();
                    if (poster.hidden || !canvas.hidden || !poster.src.includes(id + '.png?')) {
                        throw new Error('Wrong preview for ' + id);
                    }
                    const {detail: description, resources: estimate} = picker.selectedOptions[0].dataset;
                    if (detail.textContent !== description || resources.textContent !== estimate || !estimate.includes('GPU heap')) {
                        throw new Error('Wrong description or resource estimate for ' + id);
                    }
                    estimates.push(estimate);
                    stop.click();
                    if (!picker.disabled) throw new Error('Scene selection must wait for Stop');
                    const end = Date.now() + 120000;
                    while (stop.dataset.running === 'true' && (parseInt(status()) || 0) < 14 && Date.now() < end) await pause();
                    if ((parseInt(status()) || 0) < 14 || canvas.hidden || canvas.width !== 512 || canvas.height !== 512) {
                        throw new Error(id + ' failed to render: ' + status());
                    }
                    frames.push(canvas.toDataURL());
                    stop.click();
                    const stopEnd = Date.now() + 15000;
                    while (picker.disabled && Date.now() < stopEnd) await pause();
                    if (picker.disabled || status() !== 'Stopped') throw new Error(id + ' did not stop');
                }
                return [frames.length, new Set(frames).size, new Set(estimates).size];
            })()
        """
        result = ElectronCall.@js win js
        @assert result[1] >= 2 && result[1] == result[2] == result[3]
        println("All $(result[1]) Hikari scenes switched, rendered distinct 512 × 512 frames, and stopped")
    finally
        close(app)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the served demo URL")
    smoke_hikari_scenes(only(ARGS))
end
