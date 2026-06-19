# Audio Models Roadmap: Speech-to-Text, Text-to-Speech, and Speech-to-Speech

Prepared: 2026-06-19

Audience assumption: you already understand modern LLMs, agents, scaling, prompting, tool use, and production AI systems. This report focuses on what is different in audio: signal representations, alignment, latency, codecs, generation, evaluation, and where the 2024-2026 frontier is moving.

## 0. Executive Summary

The audio-model field has shifted from task-specific pipelines to native audio language models.

Old stack:

```text
speech input -> VAD -> ASR -> text LLM -> TTS -> speech output
```

Current frontier:

```text
speech/audio tokens + text tokens (+ image/video tokens) -> multimodal LLM -> audio/text actions
```

For onboarding, prioritize these recent breakthroughs:

1. Realtime native voice models are the new product frontier.
   - OpenAI's newer realtime voice models target reasoning, translation, and transcription while people speak.
   - Mistral's 2026 Voxtral Transcribe 2 family pushes low-latency STT with diarization, context biasing, word timestamps, and realtime variants.
   - Kyutai Moshi and successors show full-duplex dialogue is a distinct modeling problem, not just a fast ASR+LLM+TTS chain.

2. Open-weight speech understanding is becoming LLM-like.
   - Mistral Voxtral uses speech as an input modality for transcription, translation, summarization, QA, and audio understanding.
   - NVIDIA Canary-Qwen combines a speech encoder with Qwen-style LLM capabilities.
   - Qwen/Step/GLM families show the direction: speech/audio becomes another native modality for a general model.

3. TTS has moved from spectrogram prediction to codec tokens and flow matching.
   - VALL-E made "audio tokens as language-model tokens" the key mental model.
   - F5-TTS, E2 TTS, CosyVoice 2/3, MaskGCT, Spark-TTS, IndexTTS2, and Voxtral TTS represent the modern zero-shot/controllable/streaming TTS wave.
   - A modern TTS system is often: text normalization -> semantic token generation -> acoustic token or latent generation -> neural vocoder/codec decode.

4. Speech-to-speech is not one task.
   - Voice agent: speech in, speech out, usually dialog and tools.
   - Speech translation: source speech to target speech with content, timing, and sometimes speaker/prosody preservation.
   - Voice conversion / dubbing: preserve speaker or style while changing language/content.
   - Full-duplex spoken dialogue: listen and talk simultaneously, handle interruption, backchannels, and overlapping speech.

5. The hard problems are not only model accuracy.
   - Latency budget, turn-taking, streaming, interruptions, hallucination under silence/noise, diarization, expressive control, privacy, safety, watermarking, consent, and evaluation all matter.

Your roadmap should be:

1. Learn audio representations and metrics.
2. Learn ASR model families and streaming constraints.
3. Learn neural codecs and speech tokenization.
4. Learn modern TTS: codec LMs, diffusion/flow matching, and controllability.
5. Learn S2S/realtime dialogue: full-duplex, turn detection, and multimodal agent integration.
6. Build 3 projects: benchmark STT, clone/steer a voice safely with open models, build a realtime voice agent.
7. Read recent papers before older foundations, using older papers only to explain mechanisms.

## 1. Recent Breakthrough Radar: 2024-2026 First

### 1.1 Realtime Voice and Native Speech Interfaces

OpenAI realtime voice models and APIs are important because they treat voice agents as a first-class interface rather than a composition of ASR, text LLM, and TTS. The product implication is lower latency, interruption support, better prosody handling, and fewer losses from converting everything to text.

What to learn:

- Bidirectional streaming audio I/O.
- Turn detection: server VAD, semantic VAD, barge-in interruption.
- Function/tool calling from spoken context.
- Safety in live speech: policy behavior, transcription logs, abuse prevention, and voice identity handling.

Primary sources:

- OpenAI Realtime and audio docs: https://developers.openai.com/api/docs/guides/realtime
- OpenAI speech-to-text docs: https://developers.openai.com/api/docs/guides/speech-to-text
- OpenAI text-to-speech docs: https://developers.openai.com/api/docs/guides/text-to-speech
- OpenAI "Advancing voice intelligence with new models in the API" (2026): https://openai.com/index/advancing-voice-intelligence-with-new-models-in-the-api/
- OpenAI "Introducing next-generation audio models in the API" (2025): https://openai.com/index/introducing-our-next-generation-audio-models/

### 1.2 Voxtral: Open-Weight Speech Understanding and Realtime STT

Mistral's Voxtral line is important because it frames speech as part of the LLM interaction layer. Voxtral models are not just transcribers; they support audio understanding workflows such as transcription, translation, summarization, and QA.

The 2026 Voxtral Transcribe 2 direction is especially relevant:

- Batch transcription with diarization, context biasing, and word-level timestamps.
- Realtime transcription with configurable latency down to sub-200 ms.
- Practical deployment emphasis: lower cost, smaller models, local/edge feasibility.

Voxtral TTS closes the output side with a low-latency speech generation model, emotion steering, reference voices/open weights, and voice-agent latency targets.

Primary sources:

- Voxtral launch: https://mistral.ai/news/voxtral/
- Voxtral paper: https://arxiv.org/html/2507.13264
- Voxtral Transcribe 2: https://mistral.ai/news/voxtral-transcribe-2/
- Voxtral TTS: https://mistral.ai/news/voxtral-tts/
- Mistral speech-to-text docs: https://docs.mistral.ai/studio-api/audio/speech_to_text

### 1.3 NVIDIA Canary-Qwen and Parakeet-TDT

NVIDIA's recent ASR work matters because it combines strong production ASR engineering with LLM-era architectures.

Key models:

- Canary-Qwen 2.5B: English ASR plus LLM mode, showing the hybrid speech encoder + LLM pattern.
- Canary-1B-v2: multilingual ASR and speech-to-text translation over European languages.
- Parakeet-TDT variants: efficient transducer-style ASR using token-duration prediction for faster decoding.

Mechanism to learn:

- FastConformer encoders for speech.
- AED vs CTC/RNNT/TDT decoders.
- Token-and-Duration Transducer: jointly predict output token and duration so inference can skip frames.

Primary sources:

- NVIDIA NeMo choosing a model: https://docs.nvidia.com/nemo/speech/nightly/starthere/choosing_a_model.html
- Canary-Qwen model card: https://huggingface.co/nvidia/canary-qwen-2.5b
- Canary-1B-v2 & Parakeet-TDT-0.6B-v3 paper: https://arxiv.org/html/2509.14128
- TDT paper: https://arxiv.org/abs/2304.06795
- FastConformer paper: https://arxiv.org/abs/2305.05084

### 1.4 Omni and Audio LLMs: Qwen, Step-Audio, GLM-4-Voice

The most important trend is not "better ASR" alone. It is audio becoming a native modality for general models.

Representative models:

- Qwen3-Omni / Qwen3.5-Omni: text, image, audio, and video in a single model family, with strong audio task performance.
- Step-Audio 2: end-to-end multimodal LLM for audio understanding and speech conversation, using latent audio encoders and reasoning-centric RL.
- GLM-4-Voice: end-to-end spoken chatbot, direct speech understanding/generation, controllable emotion/intonation/speed/dialect, and low-bitrate speech tokens.

Why this matters:

- The boundary between ASR and reasoning is blurring. Audio models increasingly need to interpret tone, non-speech sounds, speaker identity, silence, interruption, and paralinguistic cues.
- These systems look more like multimodal LLMs than classic speech pipelines.

Primary sources:

- Qwen3-Omni technical report: https://arxiv.org/html/2509.17765
- Qwen3-Omni blog: https://qwen.ai/blog?from=research.research-list&id=fdfbaf2907a36b7659a470c77fb135e381302028
- Qwen3.5-Omni blog: https://qwen.ai/blog?id=qwen3.5-omni
- Step-Audio 2 technical report: https://arxiv.org/html/2507.16632
- Step-Audio 2 GitHub: https://github.com/stepfun-ai/Step-Audio2
- GLM-4-Voice paper: https://arxiv.org/abs/2412.02612
- GLM-4-Voice GitHub: https://github.com/THUDM/GLM-4-Voice

### 1.5 Modern TTS: Flow Matching, Codec Tokens, and Controllability

The newer TTS wave is defined by:

- Zero-shot voice cloning from a short prompt.
- Multilingual synthesis.
- Streaming generation.
- Controllable style, emotion, duration, speaker similarity, and speaking rate.
- Replacement of hand-engineered acoustic pipelines with neural codec tokens, flow matching, and LLM backbones.

Representative systems:

- F5-TTS: non-autoregressive flow matching with Diffusion Transformer, simplified architecture, no separate duration model.
- CosyVoice 2: streaming and non-streaming TTS in one model; LLM backbone plus chunk-aware causal flow matching.
- CosyVoice 3: scale-up and post-training for in-the-wild speech generation.
- MaskGCT: masked generative codec transformer; fully non-autoregressive zero-shot TTS without explicit alignment/duration supervision.
- Spark-TTS: LLM-based TTS using single-stream decoupled speech tokens.
- IndexTTS2: expressive and duration-controllable zero-shot TTS for applications like dubbing.
- Voxtral TTS: low-latency TTS with emotional expressiveness and voice-agent deployment goals.

Primary sources:

- F5-TTS: https://huggingface.co/papers/2410.06885
- CosyVoice 2: https://arxiv.org/abs/2412.10117
- CosyVoice 3: https://arxiv.org/abs/2505.17589
- MaskGCT: https://arxiv.org/abs/2409.00750
- Spark-TTS: https://arxiv.org/abs/2503.01710
- IndexTTS2: https://arxiv.org/html/2506.21619
- Voxtral TTS: https://mistral.ai/news/voxtral-tts/

### 1.6 Full-Duplex Speech-to-Speech: Moshi and Follow-Ons

Moshi is a key system because it treats spoken dialogue as speech-to-speech generation, not as a turn-segmented pipeline. It models the user's stream and the model's own stream in parallel, which enables interruptions, backchannels, overlapping speech, and low latency.

Key ideas:

- Streaming neural audio codec.
- Multiple audio token streams.
- "Inner monologue": predict time-aligned text tokens before audio tokens to improve linguistic quality.
- Full-duplex interaction, with practical latency around 200 ms.

Primary sources:

- Moshi paper: https://arxiv.org/abs/2410.00037
- Moshi GitHub: https://github.com/kyutai-labs/moshi
- MoshiRAG: https://kyutai.org/blog/2026-04-30-moshi-rag
- High-fidelity simultaneous S2ST / Hibiki: https://arxiv.org/html/2502.03382

## 2. Core Mental Models

### 2.1 Audio Is Not Text With More Tokens

Text:

- Discrete symbols.
- Stable tokenization.
- Semantic content mostly explicit.
- Sequence length is manageable.

Audio:

- Continuous waveform.
- High sample rate: 16 kHz, 24 kHz, 48 kHz are common.
- Semantics, speaker identity, emotion, room acoustics, noise, timing, and prosody are entangled.
- Raw sequence length is enormous. One second at 16 kHz is 16,000 samples.

Therefore, most audio models need a front-end representation:

- Spectrogram features, e.g. log-mel.
- Self-supervised embeddings, e.g. wav2vec/HuBERT-style latent units.
- Neural codec tokens, e.g. SoundStream/EnCodec/Mimi-like discrete codes.
- Learned latent encoders in multimodal LLMs.

### 2.2 The Audio Representation Ladder

Think of representations as a ladder from signal to meaning:

```text
waveform
  -> spectrogram / log-mel frames
  -> acoustic encoder states
  -> phonetic / semantic units
  -> text tokens
  -> meaning / intent / actions

waveform
  -> neural codec acoustic tokens
  -> semantic speech tokens
  -> acoustic detail tokens
  -> waveform reconstruction
```

ASR usually climbs toward text. TTS descends from text/semantics to waveform. S2S tries to stay in speech/audio space long enough to preserve timing and expressive information.

### 2.3 Three Token Types You Must Distinguish

1. Text tokens
   - BPE/SentencePiece-like tokens.
   - Good for language reasoning.
   - Bad at preserving prosody, emotion, speaker style, and non-speech sounds.

2. Semantic speech tokens
   - Discrete units from self-supervised speech models or ASR-derived tokenizers.
   - Capture linguistic/phonetic content better than raw acoustic detail.
   - Used in AudioLM, MaskGCT, CosyVoice, GLM-4-Voice-like systems.

3. Acoustic codec tokens
   - Discrete codes from neural audio codecs.
   - Capture reconstructable waveform detail: speaker timbre, pitch, prosody, noise, room.
   - Multi-codebook residual quantization is common.

Modern speech generation often separates "what is said" from "how it sounds" using semantic and acoustic tokens.

### 2.4 Alignment Is the Central Speech Problem

Text and speech do not align one-to-one.

Examples:

- One word may span many frames.
- Some frames are silence, hesitation, noise, breath, or overlap.
- Different languages have different word order; speech translation cannot wait for a complete sentence if it must be simultaneous.
- TTS needs duration/prosody, which is under-specified by text.

Classic solutions:

- CTC collapses frame-level predictions into output labels.
- Attention encoder-decoder learns soft alignment.
- RNNT does streaming alignment jointly with prediction.
- TDT adds duration prediction.
- TTS duration models predict how long phones/tokens last.

Recent solutions:

- Use LLM-like discrete speech tokens and learn sequence modeling.
- Use flow matching/diffusion to generate continuous/acoustic sequences conditioned on text and prompts.
- Use chunk-aware causal models for streaming.
- Use full-duplex multi-stream models for realtime speech dialogue.

## 3. Speech-to-Text / ASR

### 3.1 What ASR Optimizes

ASR converts audio to text. The objective is not simply "understand speech"; it is usually exact text recovery under constraints:

- Accuracy: WER/CER.
- Robustness: accents, noise, far-field microphones, overlapping speech.
- Latency: streaming partials vs batch transcription.
- Formatting: punctuation, capitalization, numbers, domain terms.
- Diarization: who spoke when.
- Timestamps: segment/word-level alignment.
- Hallucination avoidance under silence/music/noise.

### 3.2 ASR Architecture Families

#### CTC

CTC maps frame-level predictions to output tokens using a blank symbol and collapse rule.

Strengths:

- Simple.
- Parallel training.
- Fast inference.
- Often strong for offline ASR.

Weaknesses:

- Conditional independence assumptions.
- External language modeling or rescoring may help.
- Less naturally expressive for complex sequence dependencies.

Use it when:

- You need speed, simplicity, and robust baselines.
- You can accept less sophisticated streaming behavior.

#### Attention Encoder-Decoder

AED uses an acoustic encoder and autoregressive decoder with attention over encoded frames.

Strengths:

- Strong sequence modeling.
- Handles long-range language dependencies.
- Good for multilingual/multitask setups.

Weaknesses:

- Harder to stream.
- Autoregressive decoding can be slower.
- May hallucinate if decoder language prior dominates weak audio evidence.

Use it when:

- Offline accuracy and multilingual flexibility matter.

#### RNN-T / Transducer

RNNT jointly models audio frames and output tokens with an encoder, prediction network, and joint network.

Strengths:

- Streaming-friendly.
- Common in production ASR.
- Good latency/accuracy tradeoff.

Weaknesses:

- More complex training and decoding.
- Frame-by-frame decoding can be expensive.

Use it when:

- You need realtime transcription with stable partials.

#### TDT

Token-and-Duration Transducer extends transducers by predicting both the emitted token and how many input frames it covers.

Strengths:

- Faster inference by skipping frames.
- Good fit for efficient production ASR.

Weaknesses:

- More specialized implementation.
- Newer ecosystem than CTC/RNNT.

Why it matters:

- It is one of the mechanisms behind efficient Parakeet-style models.

#### Encoder + LLM / Speech-Augmented LLM

This family attaches a speech/audio encoder to a text LLM or trains a multimodal model with speech inputs.

Strengths:

- Can transcribe, summarize, answer questions, classify, translate, and follow instructions over audio.
- Can use LLM priors for punctuation, formatting, vocabulary, and reasoning.

Weaknesses:

- Higher hallucination/instruction-following risk.
- Harder to evaluate with WER alone.
- Latency/cost may be higher unless optimized.

Representative models:

- Voxtral.
- Canary-Qwen.
- Qwen/Step/GLM audio LLMs.
- OpenAI GPT-4o/gpt-4o-transcribe/gpt-realtime families.

### 3.3 ASR SOTA Landscape, Recent-First

For 2026 onboarding, track these categories:

1. Proprietary API models
   - OpenAI gpt-4o-transcribe / realtime transcription.
   - Deepgram Nova-family.
   - AssemblyAI Universal-family.
   - Google / Microsoft / Amazon speech stacks.
   - ElevenLabs Scribe.

2. Open-weight speech understanding
   - Mistral Voxtral Small/Mini and Transcribe variants.
   - NVIDIA Canary-Qwen.
   - NVIDIA Canary/Parakeet.
   - Whisper large-v3 / large-v3-turbo as the still-relevant baseline.

3. Research/omni models
   - Qwen3-Omni.
   - Step-Audio 2.
   - GLM-4-Voice.

Practical observation:

- The best production choice is rarely "the lowest WER leaderboard model." You also need latency, diarization, timestamp quality, context biasing, multilingual support, hallucination behavior, deployment cost, and license constraints.

### 3.4 ASR Evaluation

Core metrics:

- WER: word error rate = substitutions + insertions + deletions divided by reference word count.
- CER: character error rate; useful for languages without clear word segmentation or for spelling-sensitive evaluation.
- RTF / RTFx: real-time factor. RTF < 1 means faster than realtime; RTFx is the inverse style used by some model cards.
- Latency: time to first partial, partial stability, finalization delay.
- Diarization error rate if speaker labels matter.
- Timestamp error if subtitles/search matter.
- Hallucination rate under silence/noise/music/non-speech.

Datasets/benchmarks:

- Open ASR Leaderboard: multi-dataset, reproducible evaluation.
- LibriSpeech: clean read English, useful but too narrow.
- GigaSpeech: multi-domain large ASR corpus.
- Common Voice: crowd-sourced multilingual data.
- FLEURS: multilingual speech.
- Earnings-22: long-form finance calls, harder real-world English.
- AMI / meeting data: conversational multi-speaker audio.

Primary sources:

- Open ASR Leaderboard: https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- Open ASR Leaderboard paper/blog: https://huggingface.co/blog/open-asr-leaderboard
- LibriSpeech: https://www.openslr.org/12
- GigaSpeech: https://github.com/SpeechColab/GigaSpeech

### 3.5 ASR Failure Modes to Study

- Hallucination during silence or background music.
- Domain vocabulary substitution.
- Named entity errors.
- Numeral formatting errors.
- Timestamp drift.
- Speaker diarization swaps.
- Code-switching degradation.
- Low-resource language degradation.
- Accent and far-field microphone robustness.
- Prompt injection through spoken content when ASR feeds an agent.

## 4. Text-to-Speech / TTS

### 4.1 How TTS Evolved

Old pipeline:

```text
text normalization -> phonemes -> duration/pitch/energy prediction -> mel spectrogram -> vocoder
```

Modern pipeline families:

```text
text + prompt speech -> semantic tokens -> acoustic tokens -> codec/vocoder -> waveform
```

or:

```text
text + prompt speech -> flow/diffusion model over latent/acoustic representation -> waveform
```

or:

```text
text + voice/style control -> LLM-like speech token generation -> codec decoder
```

### 4.2 Why Neural Codecs Changed TTS

Neural codecs compress waveform into discrete tokens that can be modeled like language.

Key insight:

- If speech can be represented as discrete codec tokens, then TTS becomes conditional language modeling or masked/flow generation over audio tokens.

Foundational sources:

- SoundStream introduced end-to-end neural audio compression with residual vector quantization.
- EnCodec popularized high-quality neural codec tokens for downstream generative models.
- AudioLM combined semantic tokens and acoustic tokens for coherent audio generation.
- VALL-E showed neural codec language models can do zero-shot TTS with a short speaker prompt.

Primary sources:

- SoundStream: https://arxiv.org/pdf/2107.03312
- Google SoundStream blog: https://research.google/blog/soundstream-an-end-to-end-neural-audio-codec/
- EnCodec: https://arxiv.org/abs/2210.13438
- AudioLM: https://arxiv.org/abs/2209.03143
- VALL-E: https://arxiv.org/abs/2301.02111
- Microsoft VALL-E project: https://www.microsoft.com/en-us/research/project/vall-e-x/

### 4.3 Modern TTS Architecture Patterns

#### Codec Language Model TTS

Pattern:

```text
prompt audio -> codec tokens
target text -> text tokens / phonemes / semantic tokens
LM predicts target codec tokens
codec decoder reconstructs waveform
```

Strengths:

- Natural fit for LLM scaling.
- Strong zero-shot voice cloning.
- Can preserve speaker identity and acoustic environment.

Weaknesses:

- Autoregressive decoding can be slow.
- Repetition/looping issues.
- Duration control is hard unless explicitly modeled.

Examples:

- VALL-E / VALL-E 2.
- Some CosyVoice/Spark/IndexTTS-style components.

#### Flow Matching / Diffusion TTS

Pattern:

```text
condition: text + prompt speech
generate latent/acoustic representation by denoising / flow from noise to speech
vocoder/decoder -> waveform
```

Strengths:

- High audio quality.
- Non-autoregressive or partially parallel generation.
- Strong controllability potential.

Weaknesses:

- Sampling cost if many steps.
- Streaming needs careful causal/chunk design.

Examples:

- F5-TTS.
- E2 TTS.
- CosyVoice 2's chunk-aware causal flow matching component.

#### Masked Generative Codec TTS

Pattern:

```text
mask some semantic/acoustic tokens
predict masked tokens conditioned on text and prompt
iterate/refine
```

Strengths:

- Parallel generation.
- Avoids explicit duration supervision.
- Good zero-shot quality and intelligibility.

Weaknesses:

- Length prediction/control remains important.
- Iterative refinement can complicate streaming.

Example:

- MaskGCT.

#### Cascaded Semantic-to-Acoustic Systems

Pattern:

```text
text -> semantic tokens
semantic tokens + timbre/style prompt -> mel/acoustic tokens
vocoder -> waveform
```

Strengths:

- Separation of content, speaker, and acoustic style.
- Good for controllability and debugging.

Weaknesses:

- Error propagation across stages.
- More engineering surface.

Example:

- IndexTTS2.

### 4.4 TTS Evaluation

TTS evaluation is harder than ASR because "good" includes naturalness, intelligibility, voice similarity, emotion, prosody, and subjective preference.

Metrics:

- MOS: human mean opinion score for naturalness/quality.
- CMOS / pairwise preference: compare A vs B.
- WER/CER using an ASR model over generated audio: proxy for intelligibility.
- Speaker similarity: speaker verification embedding similarity.
- MCD: spectral distortion; older but still seen.
- PESQ/STOI: more common in speech enhancement/telecom, less definitive for modern generative TTS.
- Latency: time to first audio, streaming stability, real-time factor.
- Robustness: long-form consistency, multilingual pronunciation, code-switching, emotional control accuracy.

Modern warning:

- MOS is expensive and hard to compare across papers.
- Objective metrics can be gamed or poorly correlated with human preference.
- Always listen to samples and run task-specific user studies for product decisions.

### 4.5 TTS Safety and Product Constraints

Critical topics:

- Consent for voice cloning.
- Watermarking or provenance.
- Speaker identity misuse.
- Emotional manipulation.
- Fraud/scams.
- Copyright and rights around training voices.
- Disclosure requirements for synthetic speech.

For learning projects, use either:

- Your own voice with explicit consent.
- Open licensed voices.
- Synthetic/reference voices designed for model demos.

## 5. Speech-to-Speech / S2S

### 5.1 Four Meanings of Speech-to-Speech

1. Voice agent
   - User speaks; model speaks back.
   - May call tools and manage dialogue state.
   - Often productized via realtime APIs.

2. Speech-to-speech translation
   - Source language speech to target language speech.
   - Key challenge: preserve content, timing, style, and sometimes speaker identity.

3. Dubbing / voice localization
   - Translate/adapt content while aligning to video timing and preserving style.
   - Duration control is critical.

4. Full-duplex spoken dialogue
   - System can listen and speak simultaneously.
   - Handles interruption, backchannels, overlap, partial utterances.

### 5.2 Pipeline S2S vs Native S2S

Pipeline:

```text
ASR -> text LLM / translation -> TTS
```

Pros:

- Modular.
- Easier to debug.
- Can swap vendors/models.
- Text transcript is useful for logging and safety.

Cons:

- Loses prosody and nonverbal cues.
- Latency accumulates.
- Turn-taking is brittle.
- Translation timing is unnatural.

Native or semi-native:

```text
speech/audio tokens -> multimodal model -> speech/audio tokens
```

Pros:

- Lower latency potential.
- Preserves paralinguistic cues better.
- Supports interruption and full-duplex behavior.

Cons:

- Harder to inspect.
- Safety and attribution are harder.
- Evaluation is immature.
- Tool calling and deterministic control can be less reliable than text-agent stacks unless explicitly trained.

### 5.3 Important S2S Systems

#### OpenAI Realtime Voice Models

Use case:

- Production voice agents and realtime translation/transcription.

What to learn:

- Realtime API event protocol.
- Audio input/output streaming.
- Tool calling in voice loops.
- Interruption and turn detection.
- Session management and logging.

#### Moshi

Use case:

- Research-grade full-duplex spoken dialogue.

What to learn:

- Multi-stream speech token generation.
- Full-duplex modeling.
- Inner-monologue alignment between speech tokens and text.
- Streaming neural codecs.

#### Seamless / SeamlessM4T / SeamlessStreaming / SeamlessExpressive

Use case:

- Multilingual speech translation and expressive streaming translation.

What to learn:

- UnitY-style speech/text translation architecture.
- Expressive translation: prosody, rate, pauses, style.
- Simultaneous translation latency metrics.
- Watermarking and safety red-teaming for speech translation.

Primary sources:

- Seamless paper: https://arxiv.org/abs/2312.05187
- Meta Seamless publication: https://ai.meta.com/research/publications/seamless-multilingual-expressive-and-streaming-speech-translation/
- Seamless GitHub: https://github.com/facebookresearch/seamless_communication

#### Step-Audio / Qwen / GLM Voice Models

Use case:

- End-to-end spoken assistants, audio understanding, and speech conversation.

What to learn:

- Audio encoders attached to LLMs.
- Speech tokenizers.
- Speech-text interleaved pretraining.
- RL for spoken reasoning and alignment.

### 5.4 S2S Evaluation

For voice agents:

- Task success rate.
- Interruption handling.
- Latency: time to first audio, time to interruption stop, final response time.
- Human preference for naturalness.
- Tool-call correctness.
- Safety failure rate.

For speech translation:

- ASR-BLEU / ASR-COMET: transcribe generated speech, then evaluate translation.
- Human translation adequacy and fluency.
- Speaker similarity if preserving voice.
- Prosody/style preservation.
- Latency metrics: average lagging, average proportion, differentiable average lagging; recent work questions whether classic latency metrics match true user-perceived latency.

For dubbing:

- Lip-sync/duration fit.
- Translation adequacy.
- Voice similarity/style match.
- Long-form consistency.

## 6. Foundation Concepts You Need, Ordered by Payoff

### 6.1 Signal Basics

Learn enough to reason about:

- Sampling rate: 16 kHz vs 24 kHz vs 48 kHz.
- PCM audio, mono/stereo, bit depth.
- Frames/windows/hop length.
- Spectrogram and log-mel features.
- Voice activity detection.
- Noise, reverberation, far-field microphones.

You do not need deep DSP initially, but you need to know how model input is chunked and how latency appears.

### 6.2 Speech Encoders

Important encoder families:

- CNN/subsampling front-ends: reduce sequence length.
- Transformer encoders: global context.
- Conformer/FastConformer: local convolution + global attention; strong ASR backbone.
- Self-supervised encoders: wav2vec 2.0, HuBERT, data2vec.
- Audio LLM encoders: map audio into LLM-compatible embeddings/tokens.

Primary sources:

- Conformer: https://arxiv.org/abs/2005.08100
- FastConformer: https://arxiv.org/abs/2305.05084
- wav2vec 2.0: https://arxiv.org/abs/2006.11477
- HuBERT: https://arxiv.org/abs/2106.07447
- data2vec: https://arxiv.org/abs/2202.03555

### 6.3 Speech Decoders

For ASR:

- CTC.
- RNNT.
- TDT.
- AED.
- LLM decoder over audio embeddings.

For TTS/S2S:

- Autoregressive codec-token decoder.
- Non-autoregressive masked decoder.
- Flow matching / diffusion decoder.
- Neural vocoder / codec decoder.

### 6.4 Neural Codecs

Study this carefully. It is the bridge from audio waveforms to LLM-like sequence modeling.

Key terms:

- Encoder-decoder codec.
- Vector quantization.
- Residual vector quantization.
- Codebooks.
- Bitrate.
- Frame rate.
- Semantic vs acoustic tokens.
- Streaming codec latency.

Why it matters:

- Modern speech generation models usually do not generate waveforms sample-by-sample.
- They generate compressed audio tokens or latent representations, then decode to waveform.

### 6.5 Streaming and Latency

Latency sources:

- Audio capture chunk size.
- VAD / endpointing wait.
- Encoder lookahead.
- Decoder autoregression.
- Tool call latency.
- TTS time to first audio.
- Network jitter.
- Playback buffering.

Voice-agent target:

- <200 ms feels highly responsive for backchannels/interruption.
- <500 ms can feel acceptable for realtime STT partials.
- 700-1200 ms may still work for task agents but feels less natural.
- Multi-second latency feels like a pipeline, not conversation.

### 6.6 Multilingual and Code-Switching

Audio multilingual modeling is harder than text multilingual modeling because:

- Pronunciation and phoneme inventories vary.
- Scripts may not match spoken units.
- Training data quality differs by language.
- Code-switching may happen within a sentence.
- Translation may require reordering, so simultaneous translation must decide when to wait.

## 7. Applications

### 7.1 STT Applications

- Meeting transcription and summaries.
- Call-center analytics.
- Medical/legal dictation.
- Voice search.
- Subtitles and media indexing.
- Agent memory from calls.
- Compliance monitoring.
- Accessibility captions.
- Real-time translation input.

Build considerations:

- Diarization and timestamps often matter more than a small WER difference.
- Domain vocabulary and context biasing are critical.
- Redaction, retention, and privacy are product requirements.

### 7.2 TTS Applications

- Voice agents.
- Audiobook/podcast generation.
- Accessibility reading.
- Education/tutoring.
- Game/NPC voice.
- Dubbing/localization.
- Personalized assistants.
- IVR/contact center responses.

Build considerations:

- Latency for agents.
- Long-form stability for audiobooks.
- Emotion/style control for entertainment.
- Consent/provenance for voice cloning.
- Pronunciation dictionaries for names and technical terms.

### 7.3 S2S Applications

- Realtime conversational agent.
- Cross-lingual meetings.
- Live interpretation.
- Video dubbing.
- Companion/tutoring systems.
- Hands-free copilots.
- Multimodal support agents using phone/audio.

Build considerations:

- Pipeline is often best for deterministic business workflows.
- Native S2S is best when natural interaction, interruption, emotion, and latency dominate.
- Hybrid systems are common: native speech interaction plus text transcript for memory, safety, and tools.

## 8. Production Architecture Patterns

### 8.1 Practical Voice Agent Architecture

```text
client audio stream
  -> streaming VAD / turn detection
  -> realtime STT or native realtime model
  -> dialogue manager / agent runtime
  -> tool calls / retrieval / memory
  -> TTS or native audio output
  -> playback with interruption support
```

Key engineering details:

- Maintain partial transcript and final transcript separately.
- Use barge-in: stop current TTS when the user starts speaking.
- Keep audio logs only if policy and consent allow.
- Store text transcripts for debugging if possible.
- Use per-turn latency tracing.
- Evaluate interruptions and recoveries, not just final answers.

### 8.2 Pipeline vs Native Realtime Choice

Choose pipeline when:

- You need strong tool determinism.
- You need auditable transcripts.
- You need vendor/model swapping.
- The workflow is task-oriented and latency tolerance is moderate.
- You need mature diarization, redaction, or compliance.

Choose native realtime when:

- Natural conversation is the product.
- Interruptions and backchannels matter.
- Prosody and emotion are important.
- Latency budget is tight.
- You want speech-to-speech translation or fully spoken interaction.

Choose hybrid when:

- You need native voice feel plus text logs/tools.
- Most serious products will land here.

### 8.3 Evaluation Harness for a Voice Product

Minimum harness:

- Audio fixture set: clean, noisy, accented, fast speech, interruptions, silence, music, multiple speakers.
- Metrics:
  - STT WER/CER.
  - diarization accuracy.
  - timestamp error.
  - time to first partial.
  - time to final transcript.
  - model response latency.
  - time to first audio.
  - interruption stop latency.
  - task success.
  - human naturalness/preference.
- Regression tests:
  - named entities.
  - numerals.
  - domain vocabulary.
  - code-switching.
  - prompt injection via audio transcript.
  - hallucination on non-speech.

## 9. 10-Week Learning Roadmap

### Week 1: Audio Fundamentals for ML Engineers

Goal:

- Be comfortable with waveform, sample rate, frames, spectrograms, and streaming chunks.

Do:

- Load audio in Python with `torchaudio` or `librosa`.
- Plot waveform, spectrogram, log-mel.
- Resample 48 kHz to 16 kHz and observe quality/size changes.
- Implement simple VAD using WebRTC VAD or Silero VAD.

Read:

- SoundStream blog/paper sections on codec motivation.
- Conformer intro.

Deliverable:

- Notebook: audio loading, chunking, VAD, spectrogram visualization.

### Week 2: ASR Baselines and Evaluation

Goal:

- Understand WER/CER, timestamps, and why benchmarks differ.

Do:

- Run Whisper large-v3-turbo or faster-whisper on 20 audio clips.
- Run one current API model such as OpenAI gpt-4o-transcribe or a commercial STT API.
- Compare WER, timestamp quality, cost, and latency.

Read:

- Whisper paper.
- Open ASR Leaderboard blog.
- OpenAI speech-to-text docs.

Deliverable:

- `asr_benchmark.md`: model comparison table and failure examples.

### Week 3: ASR Architectures

Goal:

- Understand CTC, AED, RNNT, TDT, and encoder+LLM ASR.

Do:

- Read and diagram Conformer, FastConformer, TDT.
- Inspect NVIDIA NeMo model docs.
- Run a Parakeet/Canary model locally if hardware permits.

Read:

- Conformer.
- FastConformer.
- TDT.
- Canary/Parakeet report.

Deliverable:

- One-page architecture comparison: CTC vs AED vs RNNT/TDT vs speech LLM.

### Week 4: Speech Self-Supervision and Tokenization

Goal:

- Understand why wav2vec/HuBERT-like encoders matter and how semantic units differ from acoustic codec tokens.

Do:

- Extract embeddings from a wav2vec/HuBERT model.
- Compare embeddings across speakers saying same phrase.
- Read AudioLM tokenization scheme.

Read:

- wav2vec 2.0.
- HuBERT.
- AudioLM.

Deliverable:

- Notes: semantic tokens vs acoustic tokens with examples.

### Week 5: Neural Audio Codecs

Goal:

- Understand codec token generation and why it enables TTS/S2S.

Do:

- Run EnCodec or a similar codec on sample speech.
- Inspect codebook count, token frame rate, bitrate.
- Reconstruct audio at different bitrates.

Read:

- SoundStream.
- EnCodec.
- AudioLM.
- VALL-E.

Deliverable:

- Notebook: encode/decode speech, inspect discrete tokens, compare quality.

### Week 6: Modern TTS

Goal:

- Understand codec LM TTS, flow matching TTS, masked codec TTS, and streaming TTS.

Do:

- Run one open TTS model: F5-TTS, CosyVoice, MaskGCT, Spark-TTS, or IndexTTS if feasible.
- Generate the same sentence with multiple style prompts.
- Measure time to first audio and real-time factor.

Read:

- F5-TTS.
- CosyVoice 2/3.
- MaskGCT.
- IndexTTS2.

Deliverable:

- TTS comparison: naturalness, intelligibility, speaker similarity, latency, controllability.

### Week 7: Realtime Voice Agent Stack

Goal:

- Build a minimal voice agent and understand operational constraints.

Do:

- Build browser or Python streaming client.
- Use realtime STT + LLM + TTS pipeline first.
- Add interruption/barge-in.
- Log latency spans.

Read:

- OpenAI realtime docs.
- Mistral Voxtral Transcribe 2 docs/blog.

Deliverable:

- Voice agent demo with latency trace.

### Week 8: Native Speech-to-Speech and Full Duplex

Goal:

- Understand what native S2S changes relative to pipeline agents.

Do:

- Study Moshi architecture.
- Run Moshi demo locally if feasible.
- Compare user experience against your pipeline agent.

Read:

- Moshi paper.
- Moshi GitHub.
- MoshiRAG.

Deliverable:

- Short writeup: pipeline voice agent vs full-duplex speech model.

### Week 9: Speech Translation and Dubbing

Goal:

- Understand S2TT/S2ST, simultaneous translation, expressive preservation, and dubbing constraints.

Do:

- Test SeamlessM4T or another speech translation model.
- Translate a short clip and evaluate content/timing.
- Try TTS back-end for target language.

Read:

- Seamless paper.
- Hibiki / high-fidelity simultaneous S2ST.
- Latency metrics paper for simultaneous ST.

Deliverable:

- Demo: speech in language A -> speech in language B, with latency and quality notes.

### Week 10: Frontier Audio LLMs and Research Map

Goal:

- Understand audio LLMs as part of general multimodal intelligence.

Do:

- Compare Qwen/Step/GLM/Voxtral/OpenAI model families.
- Build a research matrix: modality, input/output, architecture, latency, license, training signal, tasks.
- Pick a niche for deeper exploration.

Read:

- Voxtral paper.
- Qwen3-Omni.
- Step-Audio 2.
- GLM-4-Voice.

Deliverable:

- Research map and 3-month specialization plan.

## 10. What to Read First

### Priority A: Current Breakthroughs

Read these first because they define the current frontier:

1. OpenAI Realtime/audio docs and 2026 voice model update.
2. Mistral Voxtral Transcribe 2 + Voxtral TTS blogs/docs.
3. Voxtral paper.
4. NVIDIA Canary-Qwen model card and Canary/Parakeet paper.
5. CosyVoice 2/3.
6. F5-TTS.
7. MaskGCT.
8. Step-Audio 2.
9. Qwen3-Omni / Qwen3.5-Omni.
10. Moshi.

### Priority B: Mechanism Foundations

Read these after the frontier papers, or in parallel when a concept blocks you:

1. SoundStream.
2. EnCodec.
3. AudioLM.
4. VALL-E.
5. Conformer.
6. FastConformer.
7. TDT.
8. Whisper.
9. wav2vec 2.0.
10. HuBERT.

### Priority C: Evaluation and Product Reality

1. Open ASR Leaderboard.
2. TTS evaluation papers/resources around MOS/objective metrics.
3. Simultaneous speech translation latency metrics.
4. Safety papers/system cards for realtime voice and speech translation.

## 11. Suggested Hands-On Projects

### Project 1: STT Benchmark Harness

Build:

- A script that runs several STT models/APIs over the same audio set.
- WER/CER calculation.
- Latency measurement.
- Qualitative failure annotation.

Audio set:

- 5 clean clips.
- 5 noisy clips.
- 5 accented clips.
- 5 multi-speaker clips.
- 5 domain-specific clips with names/numbers.
- 5 silence/music/non-speech clips.

Expected learning:

- Why WER is insufficient.
- Why partial transcript stability matters.
- How hallucination appears.

### Project 2: Neural Codec Playground

Build:

- Encode/decode audio with a neural codec.
- Visualize token rates and codebooks.
- Reconstruct at different bitrate settings.
- Compare generated/reconstructed audio.

Expected learning:

- Why codec tokens make audio LMs possible.
- How acoustic detail differs from semantic content.

### Project 3: TTS Model Comparison

Build:

- Run one flow-matching TTS and one codec-token TTS.
- Use same target text and same prompt voice.
- Evaluate intelligibility, similarity, naturalness, speed, controllability.

Expected learning:

- Why duration/prosody is hard.
- How voice cloning differs from style control.

### Project 4: Realtime Voice Agent

Build:

- Realtime streaming voice agent.
- Barge-in.
- Tool call.
- Latency trace.
- Transcript and audio output logs.

Expected learning:

- Real product issues: VAD, partials, interruption, tool latency, audio playback.

### Project 5: S2S Translation/Dubbing Prototype

Build:

- Source speech -> transcription/translation -> target speech.
- Optional: try a native S2ST model.
- Evaluate translation and duration fit.

Expected learning:

- Why S2S is not just ASR + MT + TTS.
- Why latency and prosody preservation are core.

## 12. Research Map by Task

### ASR / STT

| Area | Current representative systems | Mechanism to study | Product question |
| --- | --- | --- | --- |
| Batch transcription | gpt-4o-transcribe, Voxtral Mini Transcribe V2, Canary-Qwen, Whisper | encoder-decoder, speech LLM, context biasing | accuracy, diarization, timestamps, cost |
| Realtime transcription | OpenAI realtime transcription, Voxtral Realtime, streaming FastConformer/RNNT | VAD, streaming encoder, RNNT/TDT, partial stability | sub-200/500 ms latency, barge-in |
| Open-weight ASR | Voxtral, Canary/Parakeet, Whisper | FastConformer, TDT, audio LLM | local deploy, license, hardware |
| Audio understanding | Voxtral, Qwen, Step-Audio, GLM | audio encoder + LLM | summarize/QA/classify without pure transcript |

### TTS

| Area | Current representative systems | Mechanism to study | Product question |
| --- | --- | --- | --- |
| Zero-shot cloning | F5-TTS, CosyVoice, MaskGCT, Spark-TTS, IndexTTS2 | prompt conditioning, semantic/acoustic tokens | consent, similarity, robustness |
| Streaming TTS | CosyVoice 2, Voxtral TTS, commercial APIs | causal/chunk flow, streaming codec decoder | time to first audio |
| Expressive/controllable TTS | IndexTTS2, Voxtral TTS, GLM voice systems | style tokens, emotion control, duration control | can you steer without artifacts? |
| Long-form TTS | commercial systems, newer open families | stability, paragraph prosody, memory | audiobook/podcast quality |

### Speech-to-Speech

| Area | Current representative systems | Mechanism to study | Product question |
| --- | --- | --- | --- |
| Voice agents | OpenAI Realtime, pipeline stacks | full-duplex, turn detection, tool calling | naturalness vs determinism |
| Full-duplex dialogue | Moshi, GLM-4-Voice, Step-Audio | multi-stream speech tokens | interruption/overlap |
| Speech translation | Seamless, Hibiki, Voxtral translation | simultaneous ST, expressive preservation | latency vs translation quality |
| Dubbing/localization | IndexTTS2 + translation/TTS stacks | duration control, voice preservation | lip sync, style consistency |

## 13. Common Traps for LLM Experts Entering Audio

1. Assuming transcript is the whole input.
   - Tone, hesitation, interruptions, background, and speaker identity can change meaning.

2. Overweighting WER.
   - For agents, latency and partial stability may matter more.
   - For call analytics, diarization and timestamps may matter more.

3. Treating TTS as solved.
   - Natural short samples can hide long-form instability, pronunciation errors, and control failures.

4. Ignoring streaming.
   - Offline model quality may not translate to realtime products.

5. Underestimating audio data quality.
   - Transcripts, segmentation, speaker labels, noise labels, and consent are expensive.

6. Thinking native S2S is always better.
   - Pipelines remain easier to debug, audit, and control.

7. Forgetting safety.
   - Voice cloning and realtime persuasion raise stronger abuse risks than plain text generation.

## 14. Glossary

ASR: Automatic speech recognition; speech to text.

AST: Automatic speech translation; speech to translated text.

S2ST: Speech-to-speech translation.

TTS: Text to speech.

VAD: Voice activity detection.

WER: Word error rate.

CER: Character error rate.

RTF: Real-time factor; inference time divided by audio duration.

Codec: Encoder/decoder that compresses and reconstructs audio.

Neural audio codec: Learned codec, often with vector quantization.

RVQ: Residual vector quantization; multiple quantizers progressively encode residual error.

Semantic token: Discrete token representing speech content/phonetic/linguistic information.

Acoustic token: Discrete token representing reconstructable audio detail.

Conformer: Transformer plus convolution architecture for speech.

CTC: Connectionist temporal classification.

RNNT: Recurrent neural network transducer.

TDT: Token-and-Duration Transducer.

AED: Attention encoder-decoder.

Flow matching: Generative modeling method that learns a vector field transforming noise/base distribution into data.

Diffusion Transformer: Transformer used inside diffusion/flow generation.

MOS: Mean opinion score for subjective speech quality.

Barge-in: User interrupts while the system is speaking.

Full duplex: System can listen and speak at the same time.

## 15. Source List

Recent voice/realtime:

- OpenAI Realtime docs: https://developers.openai.com/api/docs/guides/realtime
- OpenAI speech-to-text docs: https://developers.openai.com/api/docs/guides/speech-to-text
- OpenAI text-to-speech docs: https://developers.openai.com/api/docs/guides/text-to-speech
- OpenAI 2026 voice intelligence update: https://openai.com/index/advancing-voice-intelligence-with-new-models-in-the-api/
- OpenAI 2025 next-generation audio models: https://openai.com/index/introducing-our-next-generation-audio-models/

Recent ASR/audio understanding:

- Mistral Voxtral: https://mistral.ai/news/voxtral/
- Voxtral paper: https://arxiv.org/html/2507.13264
- Voxtral Transcribe 2: https://mistral.ai/news/voxtral-transcribe-2/
- Mistral speech-to-text docs: https://docs.mistral.ai/studio-api/audio/speech_to_text
- NVIDIA NeMo model selection: https://docs.nvidia.com/nemo/speech/nightly/starthere/choosing_a_model.html
- Canary-Qwen 2.5B model card: https://huggingface.co/nvidia/canary-qwen-2.5b
- Canary-1B-v2 & Parakeet-TDT-0.6B-v3: https://arxiv.org/html/2509.14128
- Qwen3-Omni: https://arxiv.org/html/2509.17765
- Qwen3-Omni blog: https://qwen.ai/blog?from=research.research-list&id=fdfbaf2907a36b7659a470c77fb135e381302028
- Qwen3.5-Omni blog: https://qwen.ai/blog?id=qwen3.5-omni
- Step-Audio 2: https://arxiv.org/html/2507.16632
- GLM-4-Voice: https://arxiv.org/abs/2412.02612

Recent TTS:

- Voxtral TTS: https://mistral.ai/news/voxtral-tts/
- F5-TTS: https://huggingface.co/papers/2410.06885
- CosyVoice 2: https://arxiv.org/abs/2412.10117
- CosyVoice 3: https://arxiv.org/abs/2505.17589
- MaskGCT: https://arxiv.org/abs/2409.00750
- Spark-TTS: https://arxiv.org/abs/2503.01710
- IndexTTS2: https://arxiv.org/html/2506.21619

Speech-to-speech:

- Moshi: https://arxiv.org/abs/2410.00037
- Moshi GitHub: https://github.com/kyutai-labs/moshi
- MoshiRAG: https://kyutai.org/blog/2026-04-30-moshi-rag
- Seamless: https://arxiv.org/abs/2312.05187
- Meta Seamless page: https://ai.meta.com/research/publications/seamless-multilingual-expressive-and-streaming-speech-translation/
- Seamless GitHub: https://github.com/facebookresearch/seamless_communication
- Hibiki / high-fidelity simultaneous S2ST: https://arxiv.org/html/2502.03382

Foundations:

- SoundStream: https://arxiv.org/pdf/2107.03312
- Google SoundStream blog: https://research.google/blog/soundstream-an-end-to-end-neural-audio-codec/
- EnCodec: https://arxiv.org/abs/2210.13438
- AudioLM: https://arxiv.org/abs/2209.03143
- VALL-E: https://arxiv.org/abs/2301.02111
- Conformer: https://arxiv.org/abs/2005.08100
- FastConformer: https://arxiv.org/abs/2305.05084
- Token-and-Duration Transducer: https://arxiv.org/abs/2304.06795
- Whisper: https://arxiv.org/abs/2212.04356
- wav2vec 2.0: https://arxiv.org/abs/2006.11477
- HuBERT: https://arxiv.org/abs/2106.07447
- data2vec: https://arxiv.org/abs/2202.03555

Evaluation:

- Open ASR Leaderboard: https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- Open ASR Leaderboard blog: https://huggingface.co/blog/open-asr-leaderboard
- LibriSpeech: https://www.openslr.org/12
- GigaSpeech: https://github.com/SpeechColab/GigaSpeech
- TTSDS2: https://arxiv.org/html/2506.19441
- Simultaneous ST latency metrics: https://arxiv.org/html/2509.17349

