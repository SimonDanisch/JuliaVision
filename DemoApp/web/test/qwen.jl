using ElectronCall, Mantle, Bonito

function smoke_qwen(url)
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=extension.electron_args())
    try
        window = ElectronCall.Window(app, url; width=470, height=900)
        js = raw"""
            (async () => {
                const card = document.querySelector('#qwen');
                const prompt = card.querySelector('[data-text-prompt]');
                const output = card.querySelector('[data-text-output]');
                const toggle = card.querySelector('[data-toggle]');
                const generate = card.querySelector('[data-generate]');
                const status = card.querySelector('[role=status]');
                const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
                const results = [];
                for (const [question, answer] of [
                    ['What is 2 + 2? Answer with only the number.', '4'],
                    ['What is the capital of France? Answer with only the name.', 'Paris'],
                    ['What is 2 + 2? Answer with only the number.', '4']
                ]) {
                    prompt.value = question;
                    (results.length ? generate : toggle).click();
                    const deadline = Date.now() + 240000;
                    while ((status.textContent !== 'Complete' || generate.hidden || generate.disabled) &&
                        toggle.dataset.running === 'true' && Date.now() < deadline) await wait(100);
                    if (status.textContent !== 'Complete' || generate.hidden || generate.disabled)
                        throw new Error('Generation failed: ' + status.textContent);
                    if (output.textContent.trim().replace(/[.!]$/, '') !== answer)
                        throw new Error('Unexpected output: ' + output.textContent);
                    results.push(output.textContent);
                }
                prompt.value = 'Write a long story about sailing across the Pacific.';
                generate.click();
                const deadline = Date.now() + 60000;
                while (status.textContent !== 'Generating…' && toggle.dataset.running === 'true' &&
                    Date.now() < deadline) await wait(25);
                if (status.textContent !== 'Generating…') throw new Error('Third run did not start generation');
                toggle.click();
                while (toggle.dataset.running === 'true' && Date.now() < deadline) await wait(25);
                if (status.textContent !== 'Stopped' || prompt.disabled || toggle.textContent !== 'Start')
                    throw new Error('Stop did not release the text demo');
                return results;
            })()
        """
        println("Qwen answered repeated prompts in one session and stopped cleanly: ", ElectronCall.@js window js)
    finally
        close(app)
    end
end
