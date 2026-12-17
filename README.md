# Investigation of the modality gap in Voxtral-Mini-3B


[Voxtral-Mini-3B](https://arxiv.org/abs/2507.13264) is a Speech Understanding Model : audio and text as inputs, text as output. It can transcribe a speech extract or answer questions about its content. Voxtral first uses Whisper to encode the 16 kHz audio into 50 Hz frames of continuous embeddings. Then, an adapter downsamples them to 12.5 Hz and projects them into the token embedding space of a language model based on Ministral 3B. The audio extract and the text tokens of the question now live in this same embedding space. After concatenating them in the order [audio], [text], the language model generates the answer autoregressively, one text token at a time, conditioned on both the audio and the question. 


I wanted to investigate what this Speech Understanding Model does with paralinguistic information. Voxtral is supervised with transcripts, so nothing teaches it to describe how something is said. If we ask, in-context, "What emotion does the speaker express ?", we expect it to fail (spoiler : it does ! it answers at chance level). On the other hand, the language model reads the audio embeddings directly, not a transcript, so some acoustic information may still be preserved. This raises two questions:

1) How much of this acoustic information is preserved through the layers?
2) Can we teach the model to use it, without degrading its understanding of what is said?

## Dataset and metric

In [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), 91 actors say the same 12 sentences with six emotions (anger, disgust, fear, happiness, neutral and sadness). So the words say nothing about the emotion, only the voice does.

I also track two easier tasks: which sentence was said (pure semantics), and the speaker's gender (acoustic, like the emotion). All tests are done on actors never seen in training.

Since chance is different for each task (1/12, 1/2 and 1/6), I normalize the scores: 0% is chance, 100% is perfect.

$$\text{score} = \frac{\text{balanced accuracy} - \text{chance}}{1 - \text{chance}}$$

## Baseline: in-context learning

I first describe the task in the prompt as a multiple-choice question, with no training and no solved example.

Voxtral scores 99.8% on the sentence and 88% on the gender, but 0% on the emotion. It answers "neutral" about 80% of the time, whatever the emotion.

## Linear probing

This experiment answers our first question : How much of this acoustic information is preserved through the layers? To check, I freeze Voxtral, average its hidden states over the audio, and train a linear classifier (the *probe*) to predict the emotion. I do this at ten points of the model, the black dots below.

![Architecture of Voxtral, with the probe points](figures/architecture_en.png)

![Probe scores along the model, compared with its answers](figures/probe_figure_en.png)

The curves show what the model encodes (probes), and the right column shows what it says (its answers). For the emotion (in orange), the probe scores 72% after the encoder, and still 61% at the last layer. Most of the information is therefore preserved through the layers.

## LoRA

This experiment answers our second question : Can we teach the model to use it, without degrading its understanding of what is said? I freeze Voxtral and finetune a [LoRA](https://arxiv.org/abs/2106.09685) on the query and value matrices of the last ten layers of the language model.


Each training example is an audio extract, a question about the emotion (one of five phrasings), and the answer in one word. For every three emotion examples, I add one transcription example, to avoid catastrophic forgetting. I use AdamW and a learning rate of 2e-4, a single epoch.

On an open question never seen during training, the score goes from 3.9% to 37%, which closes about 60% of the gap with the last probe. The score on the sentence stays at 99.8%.

![Scores before and after the LoRA](figures/lora_figure_en.png)

## Limitations

This is a small experiment. Voxtral-Mini is a small model (3B parameters), and the LoRA has only 0.9M parameters, trained on about 5,200 clips. A larger model or more data could give different results.

The evaluation is also limited. The model's answers are tested on only 2,200 clips from 27 actors, all from CREMA-D: the same 12 short English sentences as in training, with acted emotions. I didn't test on another dataset. I also only test emotion and gender, which is a small part of the acoustic information.

The LoRA only helps when the model answers with the emotion word, as in training. If I label the emotions A, B, C... and ask for the letter, the score is still 0%: the model keeps choosing "neutral" about 75% of the time. So it has learned to *say* the emotion, not to use it for any task.

Finally, finding one sentence out of 12 is an easy test of semantics. It doesn't prove that the LoRA leaves the other abilities of the model intact: transcription errors (`asr.py`) would be a stricter test.

## Conclusion

How much of the acoustic information is preserved? For emotion, most of it. Can we teach the model to use it without degrading semantics? Only partly: with a light LoRA, the score goes from 3.9% to 37%, with no visible damage on our tests, but the model only learns to say the emotion.

## Files

| File | Role |
| --- | --- |
| `download_cremad.py` | Downloads CREMA-D |
| `extract.py` | Runs Voxtral on each clip and saves the hidden states |
| `probe.py` | Trains the linear probes |
| `behavioral.py` | Asks the model the questions |
| `lora.py` | Trains the LoRA |
| `asr.py` | Compares transcription errors before and after the LoRA |
| `plot_questions.py`, `plot_architecture.py` | Draw the figures of this README |
| `plot.py`, `plot_confusion.py` | Draw additional figures |
| `ROADMAP.md` | The question, the protocol and the answers in short (in French) |

## Running the code

```bash
python download_cremad.py data/CREMA-D
python extract.py data/CREMA-D outputs
python probe.py outputs
python behavioral.py outputs
python lora.py outputs
LORA=outputs/lora.pt python behavioral.py outputs
python plot_questions.py outputs && python plot_confusion.py outputs
```

On the GPU server, each script runs through `./run.sh` (for example `GPU=1 ./run.sh extract.py data/CREMA-D outputs`).