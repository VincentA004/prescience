<div align="center">

<img src="./static/image/MiroFish_logo_compressed.jpeg" alt="MiroFish Logo" width="75%"/>

<a href="https://trendshift.io/repositories/16144" target="_blank"><img src="https://trendshift.io/api/badge/repositories/16144" alt="666ghj%2FMiroFish | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>

简洁通用的群体智能引擎，预测万物
</br>
<em>A Simple and Universal Swarm Intelligence Engine, Predicting Anything</em>

<a href="https://www.shanda.com/" target="_blank"><img src="./static/image/shanda_logo.png" alt="666ghj%2FMiroFish | Shanda" height="40"/></a>

[![GitHub Stars](https://img.shields.io/github/stars/666ghj/MiroFish?style=flat-square&color=DAA520)](https://github.com/666ghj/MiroFish/stargazers)
[![GitHub Watchers](https://img.shields.io/github/watchers/666ghj/MiroFish?style=flat-square)](https://github.com/666ghj/MiroFish/watchers)
[![GitHub Forks](https://img.shields.io/github/forks/666ghj/MiroFish?style=flat-square)](https://github.com/666ghj/MiroFish/network)
[![Docker](https://img.shields.io/badge/Docker-Build-2496ED?style=flat-square&logo=docker&logoColor=white)](https://hub.docker.com/)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/666ghj/MiroFish)

[![Discord](https://img.shields.io/badge/Discord-Join-5865F2?style=flat-square&logo=discord&logoColor=white)](http://discord.gg/ePf5aPaHnA)
[![X](https://img.shields.io/badge/X-Follow-000000?style=flat-square&logo=x&logoColor=white)](https://x.com/mirofish_ai)
[![Instagram](https://img.shields.io/badge/Instagram-Follow-E4405F?style=flat-square&logo=instagram&logoColor=white)](https://www.instagram.com/mirofish_ai/)

[English](./README.md) | [中文文档](./README-ZH.md)

</div>

## ⚡ Overview

Prescience builds on MiroFish and OASIS to test whether neural response estimates can make simulated populations better at forecasting real events. Actors encounter news through their own feeds. The proposed mechanism updates each actor's emotional state from the articles they see, then uses that state to change their native repost probability. The resulting discussion shapes what actors know when they submit private Yes/No forecasts. The [original proposal](docs/proposal.pdf) defines the experiment against stock MiroFish, the same controller with β = 0, and the starting forecasts before discussion.

The actor state, repost controller, and [auditable forecast comparison](#event-level-forecast-evaluation) are implemented. The original TRIBE emotion readout fell short of its held-out validation criteria, so the proposed neural effect on forecast accuracy remains unverified. The [Prescience world simulation](#prescience-world-simulation) adds persistent actors and replayable interventions that help inspect how information spreads.

**MiroFish** is a next-generation AI prediction engine powered by multi-agent technology. By extracting seed information from the real world (such as breaking news, policy drafts, or financial signals), it automatically constructs a high-fidelity parallel digital world. Within this space, thousands of intelligent agents with independent personalities, long-term memory, and behavioral logic freely interact and undergo social evolution. You can inject variables dynamically from a "God's-eye view" to precisely deduce future trajectories — **rehearse the future in a digital sandbox, and win decisions after countless simulations**.

> You only need to: Upload seed materials (data analysis reports or interesting novel stories) and describe your prediction requirements in natural language</br>
> MiroFish will return: A detailed prediction report and a deeply interactive high-fidelity digital world

### Our Vision

MiroFish is dedicated to creating a swarm intelligence mirror that maps reality. By capturing the collective emergence triggered by individual interactions, we break through the limitations of traditional prediction:

- **At the Macro Level**: We are a rehearsal laboratory for decision-makers, allowing policies and public relations to be tested at zero risk
- **At the Micro Level**: We are a creative sandbox for individual users — whether deducing novel endings or exploring imaginative scenarios, everything can be fun, playful, and accessible

From serious predictions to playful simulations, we let every "what if" see its outcome, making it possible to predict anything.

## 🌐 Live Demo

Welcome to visit our online demo environment and experience a prediction simulation on trending public opinion events we've prepared for you: [mirofish-live-demo](https://666ghj.github.io/mirofish-demo/)

## 📸 Screenshots

<div align="center">
<table>
<tr>
<td><img src="./static/image/Screenshot/运行截图1.png" alt="Screenshot 1" width="100%"/></td>
<td><img src="./static/image/Screenshot/运行截图2.png" alt="Screenshot 2" width="100%"/></td>
</tr>
<tr>
<td><img src="./static/image/Screenshot/运行截图3.png" alt="Screenshot 3" width="100%"/></td>
<td><img src="./static/image/Screenshot/运行截图4.png" alt="Screenshot 4" width="100%"/></td>
</tr>
<tr>
<td><img src="./static/image/Screenshot/运行截图5.png" alt="Screenshot 5" width="100%"/></td>
<td><img src="./static/image/Screenshot/运行截图6.png" alt="Screenshot 6" width="100%"/></td>
</tr>
</table>
</div>

## 🎬 Demo Videos

### 1. Wuhan University Public Opinion Simulation + MiroFish Project Introduction

<div align="center">
<a href="https://www.bilibili.com/video/BV1VYBsBHEMY/" target="_blank"><img src="./static/image/武大模拟演示封面.png" alt="MiroFish Demo Video" width="75%"/></a>

Click the image to watch the complete demo video for prediction using BettaFish-generated "Wuhan University Public Opinion Report"
</div>

### 2. Dream of the Red Chamber Lost Ending Simulation

<div align="center">
<a href="https://www.bilibili.com/video/BV1cPk3BBExq" target="_blank"><img src="./static/image/红楼梦模拟推演封面.jpg" alt="MiroFish Demo Video" width="75%"/></a>

Click the image to watch MiroFish's deep prediction of the lost ending based on hundreds of thousands of words from the first 80 chapters of "Dream of the Red Chamber"
</div>

> **Financial Prediction**, **Political News Prediction** and more examples coming soon...

## 🔄 Workflow

1. **Graph Building**: Seed extraction & Individual/collective memory injection & GraphRAG construction
2. **Environment Setup**: Entity relationship extraction & Persona generation & Agent configuration injection
3. **Simulation**: Dual-platform parallel simulation & Auto-parse prediction requirements & Dynamic temporal memory updates
4. **Report Generation**: ReportAgent with rich toolset for deep interaction with post-simulation environment
5. **Deep Interaction**: Chat with any agent in the simulated world & Interact with ReportAgent

## 🚀 Quick Start

### Option 1: Source Code Deployment (Recommended)

#### Prerequisites

| Tool | Version | Description | Check Installation |
|------|---------|-------------|-------------------|
| **Node.js** | 18+ | Frontend runtime, includes npm | `node -v` |
| **Python** | ≥3.11, ≤3.12 | Backend runtime | `python --version` |
| **uv** | Latest | Python package manager | `uv --version` |

#### 1. Configure Environment Variables

```bash
# Copy the example configuration file
cp .env.example .env

# Edit the .env file and fill in the required API keys
```

**Required Environment Variables:**

```env
# LLM API Configuration (supports any LLM API with OpenAI SDK format)
# Recommended: Alibaba Qwen-plus model via Bailian Platform: https://bailian.console.aliyun.com/
# High consumption, try simulations with fewer than 40 rounds first
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL_NAME=qwen-plus

# Zep Cloud Configuration
# Free monthly quota is sufficient for simple usage: https://app.getzep.com/
ZEP_API_KEY=your_zep_api_key
```

To use OpenRouter free inference for simulations and reports, set these in `.env`:

```env
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=nvidia/nemotron-3.5-lightning:free
OPENROUTER_MAX_CONCURRENCY=3
OPENROUTER_REQUESTS_PER_MINUTE=20
```

From the `backend` directory, run `uv run python scripts/smoke_openrouter.py --try-fallback` to check concurrent text, tool, and ballot JSON requests. The fallback candidate is `inclusionai/ling-3.2-flash:free`. Set the model before starting a matched run so all conditions use the same model. The adapter limits request starts per process. OpenRouter applies its free-tier quota across the account.

For a paid ranked pilot, set `OPENROUTER_ALLOW_PAID=1`, `OPENROUTER_MODEL` to a paid model ID, and `OPENROUTER_PAID_PROVIDER` to an exact endpoint slug. Run `uv run python scripts/run_matched_twitter.py --paid-ranked-pilot --config /path/to/simulation_config.json --output-dir /path/to/new-pilot`. The pilot uses one provider endpoint for all three arms and shares the text-only arm's starting ballots. Its report records the exploratory design, model, and endpoint.

**Multimodal TRIBE readouts**

Freeze one video with English narration per source and include separate neutral calibration clips. In `clips.json`, paths are relative to the manifest. Compute each `sha256` from the final video bytes. Use the same transcript and visual description in the source's `content` and its initial simulation post.

```json
{
  "clips": [
    {
      "source_id": "agenda",
      "role": "source",
      "video": "agenda.mp4",
      "sha256": "<agenda SHA-256>",
      "content": "Transcript: The board will add two trips. Visuals: The proposed schedule appears."
    },
    {
      "source_id": "neutral-indoor",
      "role": "neutral_baseline",
      "video": "neutral.mp4",
      "sha256": "<neutral SHA-256>"
    }
  ]
}
```

Run inference on the CUDA machine with the existing TRIBE checkpoint, feature encoders, FFmpeg, and WhisperX installed. Cache the pinned `facebook/vjepa2-vitg-fpc64-256` revision `875c192b7b704b87d1e1d99345769632dd5f739a` in the TRIBE environment's `hf-cache` before inference. The offline Hub `refs/main` for that model must point to the pinned snapshot. Pass the frozen manifest's SHA-256 to the runner.

```bash
python scripts/run_tribe_clips.py --tribe-root /path/to/tribe-install \
  --manifest /path/to/clips.json --expected-sha '<manifest SHA-256>' --output /path/to/readouts
```

Copy `input-manifest.json`, `inference.json`, and `predictions.npz` to the scoring machine. Run the scorer with the aligned seven-map `fsaverage5` bundle. It scores the same time windows for both variants and computes a neutral baseline for each.

```bash
uv run python scripts/score_tribe_clips.py --run-dir /path/to/readouts --maps /path/to/aligned-maps.npz
```

Add `"multimodal_readouts": {"file": "readouts/multimodal-readouts.json", "variant": "full"}` at the top level of the simulation config, with a path relative to the config. Use `audio_language` for the vision ablation on the same clips. Put the manifest's `source_id` and exact `content` in each source post. In the `prescience` settings, keep the controller's seed and coefficients and omit inline `baseline` and `source_readouts`. The matched runner copies the frozen cache alongside the three run directories and records its SHA-256. Actors receive the source descriptions through their regular feeds. The controller applies clip scores as actors encounter the corresponding posts.

Multimodal scores currently require held-out validation before use as an emotion readout.

**Paired clip validation**

The [development pilot recipe](backend/fixtures/clip_readout_validation/development-pilot.json) gives one target and neutral narration and visual description for each of the six target emotions. To validate a frozen clip bundle, add a top-level `split` of `development` or `held-out` and a `pairs` array. Each pair specifies an `id`, an `emotion`, and the `target_source_id` and `neutral_source_id` of its two clips. Use the `source` role for targets, `neutral_baseline` for development neutrals, and `neutral_reference` for held-out neutrals.

After inference, run the paired evaluator from the backend directory.

```bash
uv run python scripts/evaluate_clip_readout_validation.py --run-dir /path/to/readouts \
  --maps /path/to/aligned-maps.npz
```

The evaluator saves `paired-evaluation.json` with both map differences for every pair, the full-minus-vision-ablated differences, and separate summaries for each variant. Development neutral clips provide each variant's baseline. The held-out gate uses 18 pairs and applies the proposal's three directional criteria independently to each variant.

The [held-out narrated clip set](backend/fixtures/clip_readout_validation/held-out.json) used three fresh pairs per emotion. The full variant had 13 of 18 target signs and 10 of 18 neutral signs in the expected direction, with a negative mean target difference for anger. The audio-and-language variant had 12 of 18 target signs and 11 of 18 neutral signs, with a negative mean for fear. Both variants fell short of the gate for nonzero-β forecasting.

**Offline emotion decoder probe**

From the backend directory, run the probe against the original `uploads` archives with FFmpeg and the cached OASIS text encoder.

```bash
HF_HUB_OFFLINE=1 uv run python scripts/probe_emotion_decoder.py \
  --uploads uploads --maps uploads/emotion-readout-smoke/aligned-maps.npz \
  --output uploads/emotion-decoder-probe
```

The probe fits a class-balanced ridge decoder on development stimuli. It compares pooled cortical responses, the seven map correlations, and source features. The report records directional results for paired stimuli and balanced accuracy for classifying individual stimuli. On the 18 held-out narrated pairs, balanced accuracy was 14.3% with the fixed maps, 38.1% with a learned decoder on the map scores, 48.4% with a decoder on the cortical response, and 65.9% with the transcript alone. Adding the cortical response to the transcript reduced accuracy to 58.7%. These labels describe the intended emotion of each stimulus.

Emo-FilM supplies measured fMRI and independent viewer ratings for the same films. Start with continuous valence and arousal, align the rating and response time series, and hold out whole films. Check for shared stimuli with TRIBE training. Compare the same regularized decoder on measured and predicted cortical responses and on the text, audio, and video embeddings that enter TRIBE. Test whether adding the cortical response to those embeddings improves prediction. Validate transfer to short social posts before using decoder scores as inputs to the actor state. [Emo-FilM study](https://www.nature.com/articles/s41597-025-04803-5) · [LIRIS-ACCEDE ratings](https://liris-accede.ec-lyon.fr/database.php)

**Reader-rated news post pilot**

Use `prepare_post_affect.py` with a directory containing the public iNews `train.csv` and `test_generalization_public.csv` at the same revision, their dataset API metadata as `dataset.json`, and an archived Kalshi held-out manifest. The script pools unique ratings by post and uses April 2024 for development and June and July for evaluation. The public files supply felt valence and arousal scores for the original news posts. The pilot represents each headline and message as fixed-voice narration. It also writes a Kalshi rating packet with archived pre-close source summaries and no market outcomes. [iNews public dataset](https://huggingface.co/datasets/pitehu/inews_public)

Run `run_post_affect_audio.py render --posts "$FROZEN/posts.json" --output "$NARRATION"` on macOS. Copy that directory and the audio runner, `run_tribe_validation.py` and `run_tribe_clips.py`, to the TRIBE CUDA machine. Run `run_post_affect_audio.py infer --manifest "$NARRATION/manifest.json" --expected-sha "$MANIFEST_SHA" --output "$INFERENCE"` in the existing TRIBE environment. After copying the prediction bundle back, run `evaluate_post_affect.py --frozen "$FROZEN" --audio "$NARRATION" --inference "$INFERENCE" --maps "$ALIGNED_MAPS" --output "$REPORT"` with the cached OASIS encoder and FFmpeg. The report compares held-out rating errors with and without TRIBE and records the unlabeled Kalshi transfer predictions.

On 55 held-out iNews posts, adding TRIBE to the source features lowered mean absolute arousal error from 0.487 to 0.467 and raised valence error from 0.688 to 0.748 on the seven-point scales. The pilot ran on nine unique Kalshi source summaries from five events. Measuring transfer accuracy and willingness to share requires viewer ratings for those summaries.

**Temporal arousal and repost replay**

`cache_post_speech_affect.py` runs the pinned audEERING speech model on the same frozen audio. Pass the speech cache and a Destrieux fsaverage5 atlas to `evaluate_temporal_affect.py` along with the original frozen inputs. Save the atlas with `left`, `right`, `labels`, and `space` NPZ fields from Nilearn's left and right vertex maps, label names, and the string `fsaverage5`. The evaluator compares whole-post cortical averages with regional averages, regional peak excursions, and late-versus-early changes. The timing control shuffles segments inside each post while preserving its average and peak. On the reused iNews split, the direct comparison scored 0.491 arousal MAE, the direct model plus pooled TRIBE scored 0.469, and adding temporal TRIBE to the direct model scored 0.477. [Destrieux atlas](https://nilearn.github.io/dev/modules/description/surf_destrieux_atlas.html) · [audEERING model](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)

`replay_post_affect.py --archive "$ARCHIVE" --affect-report "$TEMPORAL_REPORT" --output "$REPLAY"` matches source IDs and text hashes, audits the original OASIS runs, and updates a scalar arousal state using each actor's recorded exposure order. It applies the existing repost probability with the original targets and random draws. With β=1, the three arousal conditions and β=0 each opened 49 of 187 gates across six saved runs. The replay keeps the feed and successful repost history fixed.

`replay_tribe_magnitude.py` tests a simpler cortical RMS threshold. It compares the first eight aligned seconds of each clip with the six development neutral maps and sets the cutoff from leave-one-out neutral distances. Full TRIBE flagged 6 of 18 held-out target clips and 6 of 18 held-out neutral clips. All 33 market clips crossed the threshold in both the full and audio-only-with-language variants. The threshold changed zero of 187 repost decisions in the six audited β=0 runs, leaving 49 gates open.

**Human sharing benchmarks**

`prepare_sharing_validation.py` prepares the public unprompted broadcast-sharing responses from Study 4 of the sharing-motivation repository. It accepts the pinned Git tree receipt, stimuli, and responses under the source directory. Run the frozen texts through the post audio runner and cache the speech-affect baseline. `evaluate_sharing_validation.py --study "$STUDY" --pilot "$INEWS_PILOT" --maps "$ALIGNED_MAPS" --output "$REPORT"` fits only on the other topic for each scored article. It compares pooled arousal and pooled cortical patterns against matched direct features and within-topic shuffles. The report includes MAE on the sharing-intent scale and Brier score for rating above the scale midpoint. [Study materials and responses](https://github.com/cnlab/sharing-motivation)

`prepare_recorded_sharing.py` uses the distinct Article Sharing Task corpus. It joins each public WAV to the original article, logged shares, and measured cortical responses by article ID, checking the original stimulus metadata. It converts the WAVs to the post-audio format. Run the speech and TRIBE inference on those recordings, then use `evaluate_recorded_sharing.py` with the same flags as the survey evaluator. The report measures held-out log-share prediction and tests whether a decoder trained on measured brain-region responses recovers those responses on unseen articles. The share model uses cross-fitted regional predictions on training articles. [Original recordings and stimuli](https://github.com/cnlab/article_sharing_task) · [Logged shares and measured fMRI](https://github.com/cnlab/viralityPNAS)

The survey test used 1,761 ratings across 96 articles. Adding pooled TRIBE arousal reduced sharing-intent MAE from 5.594 to 5.552, essentially tying the constant baseline at 5.553. On the 80 original recordings, adding pooled arousal reduced log-share MAE from 1.127 to 1.116. Both paired intervals included zero. Measured regional fMRI improved log-share error over direct features, while a decoder trained to estimate those regions from TRIBE slightly increased error over the matched regional decoder trained on direct features.

**TRIBE fusion comparison**

`cache_tribe_fusion.py --archive "$STUDY" --output "$CAPTURE"` runs on the TRIBE CUDA machine against a completed post-audio archive with its original features and word alignments. It saves the frozen input embeddings, the fused representation at the input to the fMRI projection, and the cortical responses. It averages all three over the same retained segments and checks their alignment with the original cortical inference. The news corpora exercise text and audio.

`prepare_fusion_holdout.py` joins the trial order and broadcast-sharing responses from the pinned independent Study 5 files. Render and run those posts through the same audio pipeline, then capture their representations. `evaluate_tribe_fusion.py --uploads uploads --root "$CAPTURES" --maps "$ALIGNED_MAPS" --fresh "$FRESH" --output "$REPORT"` selects ridge penalties using only training data. It compares native inputs, fused features, cortical outputs, and shuffled fused features. The independent comparison fits on the earlier climate and health survey and scores only the new COVID articles. [Independent sharing study materials](https://github.com/cnlab/self-social-sharing) · [TRIBE architecture](https://arxiv.org/html/2605.04326v1#S5.SS3)

On 55 independent articles with 1,574 sharing ratings, the native inputs, fused representation, and cortical outputs scored 23.502, 23.493, and 23.538 MAE points. Adding fusion to the native inputs increased error to 23.676. On the 80 historical original recordings, fused features scored 1.136 log-share MAE, the native inputs scored 1.212, and cortical responses scored 1.142. The interval for fused versus native included zero on both datasets.

**TRIBE subcortical valuation**

`cache_tribe_valuation.py` replays the archived news recordings with Meta's pinned subcortical checkpoint. It supplies the missing build metadata from the matched cortical release, verifies the 8,808-voxel output order, and pools the 230 voxels inside the original study's ventral striatal mask. `prepare_valuation_surface.py` maps the same study's vmPFC component to 45 cortical vertices. [Meta checkpoint release](https://github.com/facebookresearch/tribev2/issues/23) · [Published valuation mask](https://neurovault.org/images/13409/) · [Human fMRI and sharing study](https://doi.org/10.1073/pnas.1615259114)

`evaluate_tribe_valuation.py --uploads uploads --captures "$SUBCORTICAL" --maps "$ALIGNED_MAPS" --surface "$SURFACE" --fresh "$FRESH" --output "$REPORT"` scores the matched media and cortex baseline, then adds the striatal readout, a shuffled striatal readout, or an equally sized thalamic control. Name the three subcortical captures `recorded`, `survey`, and `fresh` under `$SUBCORTICAL`. The protocol and results are saved with the input receipts.

Across 80 articles with 117,611 logged shares, adding the striatal mean raised held-out log-share MAE from 1.214 to 1.228. On the independent 55-article survey, it raised sharing-intent MAE from 23.527 to 23.604 points and sharing-threshold Brier from 0.3631 to 0.3660. The measured fMRI valuation probe showed a small improvement whose paired MAE interval included zero. The readout did not pass the integration criteria and remains an offline experiment.

**Prospective Kalshi benchmark**

The November 23, 2026 [market snapshot](backend/fixtures/kalshi_benchmark/market-capture-2026-11-23.json.gz) and [dated evidence](backend/fixtures/kalshi_benchmark/evidence-2026-11-23.json) reproduce four development events and 12 held-out events. The scope covers scheduled U.S. economic releases and central-bank decisions. Selection orders unresolved binary markets by close time and ticker and assigns at most one contract to each release or meeting. Evidence appears as four frozen, hashed source posts per event. The benchmark uses a dated free Nemotron endpoint and the cached stock recommendation model at a fixed revision.

```bash
uv run python scripts/enroll_kalshi.py \
  --capture fixtures/kalshi_benchmark/market-capture-2026-11-23.json.gz \
  --evidence fixtures/kalshi_benchmark/evidence-2026-11-23.json --output /path/to/benchmark
```

The command produces both event manifests, a selection ledger and three prepared configurations per event. `scripts/capture_kalshi.py` can collect a new snapshot using `fixtures/kalshi_benchmark/scope.json`. Run the stock and β=0 development comparison from the same prepared configuration. In a fresh environment, first cache the recommender with `hf download Twitter/twhin-bert-base --revision 82ac392ce81f94560c391311ee2ddd024c5ac1fc`.

```bash
export OPENROUTER_MODEL=nvidia/nemotron-3.5-lightning-20260807:free
uv run python scripts/run_matched_twitter.py --conditions stock beta-zero \
  --config /path/to/benchmark/inputs/KXPCECORE-26OCT-T0.0/repeat-1/simulation_config.json \
  --output-dir /path/to/benchmark/runs/KXPCECORE-26OCT-T0.0/repeat-1
```

Live runs verify the four post hashes, model ID, forecast deadline, and an OASIS feed receipt for each activation. The prepared β=0 runs use neutral readouts. Evaluation of the nonzero-β condition requires a validated neural readout. After close, `scripts/record_kalshi_outcomes.py --manifest /path/to/benchmark/development.json --outcomes-dir /path/to/benchmark/outcomes` records finalized Yes/No settlements for the event evaluator.

**Retrospective Kalshi benchmark**

The [settled market snapshot](backend/fixtures/kalshi_benchmark/retrospective-market-capture-2026-11-23.json.gz) covers releases and decisions that closed from October 1 through November 22, 2026. Use it with the [historical evidence](backend/fixtures/kalshi_benchmark/retrospective-evidence-2026-11-23.json) and `enroll_kalshi.py` to generate a retrospective benchmark directory. Enrollment takes the highest-volume eligible contract per release, selects 16 by contract volume, and assigns the earliest four of those to development. Each event uses its four latest verified documents published before the closing date.

The runner verifies the evidence hashes and dates the retrospective ballot prompt at the archived close. Record finalized Yes/No labels with `record_kalshi_outcomes.py` in the matching benchmark's `outcomes` directory. The event evaluator checks that each saved run belongs to the same benchmark design. Historical scores measure performance with reconstructed evidence and carry hindsight risk.

Run the retrospective stock and β=0 repeats with a configured OpenRouter API key:

```bash
uv run python scripts/run_kalshi_controls.py --benchmark /path/to/benchmark
```

The batch checks the pinned model's zero-price endpoint and the account's free request quota before each repeat. It skips completed audited repeats and archives earlier failed attempts. Use `--wait-for-quota` to keep a batch running through quota resets, or `--max-repeats` to run a smaller batch.

An exploratory nonzero-β run can use TRIBE after a failed validation check. Use `render_kalshi_evidence.py` on macOS to render the frozen pre-close summaries as narrated source cards, score each clip batch on the 4090 with `run_tribe_clips.py`, then use `prepare_kalshi_exploratory.py` to collect predictions and prepare the simulation inputs. The preparation step verifies the held-out result, checkpoint, maps, clip hashes, and source text. It uses the frozen development calibration, β=1, and zero noise to match the archived controls.

Run the batch with `--include-exploratory --wait-for-quota` to share one quota-aware queue across the three arms. The reports under the benchmark's `exploratory` directory retain the failed validation result and reference the completed control runs for the same seeds.

Each new matched forecast repeat collects starting ballots once in stock and reuses them in the other arms. A separately launched arm can use `--stock-reference /path/to/matched/repeat`. The worker checks the ballot seeds, initial observations, and prompt fingerprints where available. The starting ballots are for scoring and never enter agent memory. The event evaluator uses audited stock starting ballots as the shared reference for archived repeats too, preserving historical per-arm ballots and post-discussion scores.

**Evidence ranking experiment**

The ranked controller schedules a seeded, fixed number of repost opportunities per actor. At an opportunity, an actor can share an archived source or one of its native copies from their own observation history. Each source appears once in the candidate set. An opportunity with no eligible source falls back to the normal LLM action.

The text-only arm scores question-term coverage `t`. The TRIBE arm computes the seven-dimensional RMS distance `d` between the source readout and the actor's decayed state. The median distance of development neutral clips to their baseline sets the scale `s`. It ranks candidates by `t × (1 + w × max(0, d − s) / (d + s))`, with neural weight `w` fixed for the match. The shuffled arm uses the same rule with readouts reassigned among the event's sources. Forecast ballots and action prompts keep their ordinary text context. The audit records the opportunity schedule, candidate scores, selected sources, and how many actors saw and cited each source.

```bash
uv run python scripts/replay_evidence_ranking.py /path/to/archived/prescience \
  --calibration-cache /path/to/development/multimodal-readouts.json \
  --output /path/to/ranking-replay.json --pilot-inputs /path/to/pilot

uv run python scripts/run_matched_twitter.py \
  --config /path/to/pilot/simulation_config.json --output-dir /path/to/pilot-run \
  --conditions text-only tribe-ranked tribe-shuffled --stock-reference /path/to/stock-repeat
```

Use `--fixture-config` in place of `--config` to verify the runner with scripted model responses. For a ranked forecast evaluation, list `text-only`, `tribe-ranked`, and `tribe-shuffled` in the event manifest and save three matched repeats per event. The archived stock run or a stock arm in the same match supplies the shared pre-discussion ballots. The evaluator reports paired post-discussion Brier differences for the ranked arms. Replay keeps observed candidates and repost history fixed. A live comparison on fresh events measures changes in evidence reach and forecasts. The saved TRIBE readouts still carry the held-out validation limitation.

For an offline ranking comparison, cache one starting ballot and one update per frozen source with local Ollama and `qwen3.5:9b`. The evaluator learns ranking weights and the direct TRIBE response projection on development events. It reports held-out Brier scores and a separate result for events whose sources are all new to the ranker.

```sh
uv run python scripts/collect_source_forecasts.py --dataset "$DATASET" --output "$FORECASTS"
uv run python scripts/evaluate_source_ranking.py --dataset "$DATASET" --forecasts "$FORECASTS" \
  --maps "$ALIGNED_MAPS" --output "$REPORT"
```

**Semantic evidence ranking evaluation**

The local semantic grader scores each frozen question–source pair. The ranker fits a calibrated text score on development events, then fits a TRIBE adjustment to the remaining variation in Brier improvement. The shuffled control keeps the text score and learned weights fixed and averages all nine complete reassignments of the four readouts per event.

```sh
uv run python scripts/collect_semantic_relevance.py --dataset "$DATASET" --output "$SEMANTIC_GRADES"
uv run python scripts/evaluate_forecast_ranker.py --dataset "$DATASET" --forecasts "$FORECASTS" \
  --semantic-grades "$SEMANTIC_GRADES" --maps "$ALIGNED_MAPS" --output "$SEMANTIC_REPORT"
```

To verify the policy through OASIS, prepare a ranked config from a held-out event's frozen multimodal inputs. The runner checks the question, settlement rule, and source text hashes before using the scores. It shares the same repost opportunities across conditions and records the text score and TRIBE adjustment separately. The fixture exercises dispatch and replay verification with scripted actions and ballots.

```sh
uv run python scripts/prepare_forecast_ranker_replay.py --config "$FROZEN_EVENT_CONFIG" \
  --report "$SEMANTIC_REPORT" --output-dir "$RANKED_INPUTS"
uv run python scripts/run_matched_twitter.py --fixture-config "$RANKED_INPUTS/simulation_config.json" \
  --output-dir "$RANKED_REPLAY"
```

A frozen retrospective validation can use `--local-ranked-validation` with the live `--config` option and the pinned local `qwen3.5:9b` model. The semantic-only arm generates the shared starting ballots. The runner records the Ollama checkpoint and uses the same activation and repost schedule across all three learned ranking arms.

**Prescience forecasting engine**

The matched runner uses `stock`, `beta-zero`, and `prescience` when the config supplies `prescience.belief.forecast_update`. All three share the same starting ballots. Prescience revises each actor's probability from their starting ballot and the tagged sources in their OASIS feed. It publishes the resulting actor probabilities as the standard post-discussion ballots. The audit reconstructs those ballots and checks the citations against the feed and the hash-linked round journal.

`forecast_update` contains `prior_floor`, `update_rate`, `peer_weights` keyed by actor ID, and `sources` keyed by the tagged source IDs in `belief.sources`. Each source entry contains `confidence`, `probability_yes`, and `reference_probability_yes`. A primary document supplies the change from a source forecaster's reference probability. A peer forecast uses a null reference and provides an alternative estimate whose influence depends on the actor's advice-taking profile. A quantitative assessment can use a null reference with an explicit `channel: "direct"`. Repeated observations and relays of the same claim and origin contribute one proposal. The engine bounds the combined revision and records both the raw and calibrated starting forecast.

`scripts/evaluate_forecast_update.py` fits the floor and update rate on development events before scoring. Its `human` mode replays timestamped Good Judgment Project submissions and compares the personalized engine to a shared advice profile, the previous Bayesian updater, and the starting forecasts. Its `market` mode replays frozen Kalshi sources and verifies the saved matched stock runs. The human replay tests forecasts given advice supplied by the evaluator. The source data records independent submissions.

From `backend`, generate and run the offline demo with the pinned Good Judgment Project tables and BEAST calibration described below. The fixture takes the first chronological seven-day test case and uses its six archived starting forecasts and four pieces of advice. OASIS actions are scripted. The Prescience engine calculates the final ballots.

```bash
uv run python scripts/evaluate_forecast_update.py --output "$REPORT" human \
  --source "$GJP_TABLES" --calibration "$BEAST_REPORT" --demo-inputs "$DEMO_INPUTS"
uv run python scripts/run_matched_twitter.py --fixture-config "$DEMO_INPUTS/simulation_config.json" \
  --conditions prescience --output-dir "$DEMO_RUN"
cp "$DEMO_INPUTS/forecast_outcome.json" "$DEMO_RUN/forecast_outcome.json"
uv run python scripts/run_matched_twitter.py --report-only --output-dir "$DEMO_RUN"
```

For a live retrospective benchmark, pass `--live-inputs "$MARKET_INPUTS"` to the evaluator's `market` mode. Use `LLM_PROVIDER=ollama` with the pinned local model and run the matched runner with `--config "$MARKET_INPUTS/simulation_config.json"`. The report measures Brier after the outcome record is supplied to `--report-only`.

### Prescience world simulation

The world runner gives each actor a private forecast, evidence memory, limited attention, affect that decays over time, and trust in sources and peers. The world clock delivers dated evidence to people or groups. Actors choose whether to forward material they have attended to. OASIS executes the resulting post, feed refresh, and repost actions in a separate SQLite database for each branch. A repeated copy of a claim from the same origin contributes one belief update.

The [initial claims scenario](backend/fixtures/world_simulation/initial-claims-2026-11-25.json) starts six actors at the same historical prior and gives two communities different information. The example branches after tick zero and gives the community moderator the same release the research group receives at tick one. Its rules, roles, network, and affect inputs are scenario assumptions. The priors and release probabilities come from dated labor data. Initial peer reliance uses the BEAST calibration described below.

Run the example from `backend`.

```bash
WORLD_RUN=uploads/claims-world-demo
uv run python scripts/run_world_simulation.py run \
  --scenario fixtures/world_simulation/initial-claims-2026-11-25.json \
  --through 5 --output "$WORLD_RUN/baseline"
uv run python scripts/run_world_simulation.py branch \
  --from-run "$WORLD_RUN/baseline" --at 0 --through 5 \
  --intervene claims-nov19 --audience moderator --output "$WORLD_RUN/intervention"
uv run python scripts/run_world_simulation.py compare \
  --baseline "$WORLD_RUN/baseline" --branch "$WORLD_RUN/intervention"
uv run python scripts/run_world_simulation.py trace --run "$WORLD_RUN/intervention" --actor resident
uv run python scripts/run_world_simulation.py audit --run "$WORLD_RUN/intervention"
```

The default sharing policy uses the actor's state. Pass `--policy ollama` to the initial run to let local `qwen3.5:9b` decide whether to share an attended item or wait. A branch inherits its parent's policy and model digest. When the input to a decision is identical in both branches, the branch uses the parent's recorded response. The replay audit verifies the checkpoint chain and recomputes state without calling Ollama. To resume a failed run, branch from its last committed tick and use a fresh output directory.

Use `score --run "$WORLD_RUN/baseline" --outcome /path/to/outcome.json` once an external result is available. The outcome JSON supplies the exact scenario `question` and `settlement_rule` and the integer `outcome` (1 for Yes, 0 for No). The report gives the Brier score and whether its forecast was saved before the configured deadline. The claims intervention models information reaching actors. The published claims count comes from outside the simulation.

The claims scenario reports both the event forecast and the mean belief of the actors. Its `event_forecast` settings identify a direct baseline release, group scored sources by underlying evidence, and assign each actor a stable strategy ID. Once the baseline release has occurred, the event forecast starts at its probability. Attended estimates from evidence groups outside the baseline can contribute a bounded revision. Each strategy gets one proposal per group. When the baseline already includes a release, its reposts affect the population forecast only.

Strategy weights use Brier improvement over the direct baseline on earlier resolved events in the same scope. The estimate starts at equal weights and shrinks toward equality with an eight-event prior. Run `skill-record --run "$WORLD_RUN/baseline" --outcome /path/to/outcome.json` to export feedback from an original forecast saved before the deadline. Include the `event_id` and the UTC `available_at` timestamp in the outcome. Pass an array of earlier records to `prepare_world_claims.py --skill-history` when compiling the next scenario. The run freezes these records for checkpoint replay.

```bash
uv run python scripts/evaluate_world_forecast.py --output "$WORLD_RUN/claims-replay.json" \
  claims --saved "$SAVED_CLAIMS_WORLDS" --outcomes "$ARCHIVED_OUTCOMES"
uv run python scripts/evaluate_world_forecast.py --output "$WORLD_RUN/human-advice-replay.json" \
  human --source "$GJP_TABLES"
```

The claims replay reads saved OASIS journals. The human-advice replay uses archived Good Judgment Project probabilities with simulated evidence assignments. It compares the adaptive policy with equal strategy weights, the early-ballot baseline, and the final mean actor belief.

Run the full Kalshi holdout with the frozen archive, source scores, and previous matched controls.

```bash
uv run python scripts/benchmark_world_validation.py --archive "$KALSHI_ARCHIVE" \
  --cached "$SOURCE_SCORES" --controls "$MATCHED_CONTROL_RUNS" \
  --reference "$ALFRED_CLAIMS_CSV" --calibration "$BEAST_REPORT" \
  --output "$WORLD_VALIDATION"
```

Each new world uses the six archived starting ballots, their initial source assignments, and three OASIS ticks. The benchmark verifies the prior stock, β=0, and Prescience runs, then writes event forecasts, Brier scores, and journal digests. The no-relay control uses the same initial feeds and actor profiles. The report groups weekly claims and the other questions so that the claims reference class can be assessed separately.

Run the evidence-priority diagnostic on the saved retrospective worlds. The candidate prioritizes scored evidence outside the families credited to the starting forecast, while using the usual actor attention limits and sharing thresholds. The full-access comparison gives every actor the capacity to read every release. This policy is experimental.

```bash
uv run python scripts/evaluate_world_evidence_priority.py \
  --archive "$WORLD_VALIDATION" --output "$WORLD_DIAGNOSTIC"
```

For a prospective comparison, use the first three rounds of the frozen prospective configurations and set their `prospective_benchmark.model` to `qwen3.5:9b` and `source_cutoff_at` to the manifest cutoff. Run stock and β=0 with `LLM_PROVIDER=ollama` under one output directory per event. The world run reuses the stock starting ballots and checks the pinned checkpoint and source hashes. Use the same command with `--outcomes` in place of `--controls` and `--event` to score saved probabilities once Kalshi has finalized the outcomes.

Prescience market worlds automatically apply the bundled calibration when an unemployment, monthly headline CPI, or monthly core PCE contract has a matching dated release in its evidence pack. The compiled world records the source, estimate, and calibration hash. The model enters the world forecast after an actor reads that source. The report includes the same numerical estimate as a standalone baseline, alongside stock, β=0, and a world without reposts.

```bash
uv run python scripts/run_world_prospective.py --archive "$PROSPECTIVE_ARCHIVE" \
  --controls "$PROSPECTIVE_CONTROLS" --output "$PROSPECTIVE_WORLD" \
  --event KXFEDDECISION-26DEC-C25 KXCPICOREYOY-26NOV-T2.0
```

**Experimental clip attention**

A world scenario can supply a `media_attention` object with a `method`, `artifact_sha256`, `actor_weights`, and `sources` keyed by evidence ID. Each source row contains a `clip_sha256`, the SHA-256 of its exact post text in `content_sha256`, clip-relative `start_seconds` and `end_seconds`, and a `score` from zero to one. An actor's weight blends the readout with the source's ordinary salience after delivery. The attention trace records both scores, the weight, and the excerpt provenance.

`run_tribe_tvsum.py` prepares and scores original TVSum excerpts. Use `prepare --exclude "$PILOT_MANIFEST"` on the 4090 to select fresh videos, then run `infer` to cache the matched audio, video, and TRIBE features. Score the fresh clips with `score --study "$FRESH" --training "$PILOT"`. The output contains readouts for ordinary media, TRIBE, and shuffled TRIBE.

```bash
uv run python scripts/replay_world_media_attention.py --study "$FRESH" \
  --readouts "$FRESH/report.json" --output "$MEDIA_WORLDS"
```

The replay uses the same actors, source texts, initial feeds, and follower graph in all three arms. It scores first attention and native reposts against human importance ratings after all of the worlds have run. The excerpts in this benchmark carry timestamps and media links. The scores come from the original footage.

**Fork a liquidity run**

The [liquidity scenario](backend/fixtures/world_simulation/liquidity-run.json) gives six actors deposits, cash deadlines, different rewards for waiting, and different responses to risk. Actors form their bank beliefs from OASIS feeds. They can wait, request verification, or withdraw. Social warnings use native reposts. Financial decisions use a separate ledger, and actors see prior withdrawal requests from people they follow. The ledger clears all requests for a tick in an order derived from the seed. It records a liquidity failure when it cannot fund a request and settles that outcome at the scenario's closing tick.

From `backend`, run the baseline, then fork its checkpoint after tick zero. Both worlds have already paid the shopkeeper at that point. Deliver the verified opening-reserve statement to two connected depositors in the fork.

```bash
BANK_RUN=uploads/liquidity-demo
BANK_SCENARIO=fixtures/world_simulation/liquidity-run.json
uv run python scripts/run_world_simulation.py run --scenario "$BANK_SCENARIO" \
  --through 4 --output "$BANK_RUN/baseline"
uv run python scripts/run_world_simulation.py branch --from-run "$BANK_RUN/baseline" \
  --at 0 --through 4 --intervene reserve-disclosure --audience contact-leads \
  --output "$BANK_RUN/disclosure"
uv run python scripts/run_world_simulation.py compare --baseline "$BANK_RUN/baseline" \
  --branch "$BANK_RUN/disclosure"
uv run python scripts/run_world_simulation.py trace --run "$BANK_RUN/disclosure" --actor broker
uv run python scripts/run_world_simulation.py audit --run "$BANK_RUN/disclosure"
uv run python scripts/evaluate_bank_forks.py --scenario "$BANK_SCENARIO" \
  --output "$BANK_RUN/seed-sweep.json"
```

The sweep reuses paired actor decision draws across each fork and compares with the fear term set to zero. The actors, opening balance, mood dynamics, and action rules are synthetic assumptions. The reported frequencies describe this scenario.

To check the fear-memory feature against human choices, download `BTV_datacontagion_MS.tab` from the authors’ replication data and set `BANK_CHOICE_TABLE` to its path. The benchmark compares withdrawal predictions from the lab payoffs and participants’ pre-choice beliefs with and without computed threat and fear memory. It holds out entire four-person groups. [Replication data](https://doi.org/10.11588/DATA/10074/PTD43I)

```bash
uv run python scripts/evaluate_bank_choices.py --choices "$BANK_CHOICE_TABLE" \
  --output "$BANK_RUN/human-choices.json"
```

**Structured evidence experiments**

`scripts/collect_macro_releases.py` saves the original BLS and BEA releases from ALFRED, pairing each inflation index with its previous-month level as published in the same vintage. `scripts/evaluate_macro_evidence.py` fits earlier releases, tests later ones, and compares the new estimates with archived OASIS controls. It also exports `macro_calibration.json`, the artifact bundled with the market-world compiler. [ALFRED initial releases](https://alfred.stlouisfed.org/help/downloaddata#outputformats)

```bash
uv run python scripts/collect_macro_releases.py --output "$MACRO_RELEASES"
uv run python scripts/evaluate_macro_evidence.py --releases "$MACRO_RELEASES" \
  --archive "$KALSHI_ARCHIVE" --worlds "$WORLD_VALIDATION" --output "$MACRO_VALIDATION"
```

`scripts/evaluate_actor_revisions.py --source "$GJP_TABLES" --output "$REVISION_REPORT" --worlds "$REVISION_WORLDS"` tests how much predictive value comes from the same people's revisions and from distinct outside forecasters. The weights are fitted on earlier questions. The OASIS replay uses genuine archived probabilities with a simulated social network, verifies each contribution against observed evidence, and counts forwarded copies once. [Good Judgment Project dataset](https://doi.org/10.7910/DVN/BPCDH5)

`scripts/evaluate_joint_forecast.py` compares prior-conditioned joint assessment with the stock ballot prompt over the same frozen sources. It records the model digest, request hashes, probability, and evidence citations. The prompt comparison uses no OASIS conversation history. On the 12 archived test events the stock-style prompt scored 0.0929 Brier and the joint assessment scored 0.1897 before shrinkage. The update weight selected on the four development events was zero. This prompt remains an offline experiment.

`scripts/benchmark_claims_forecasts.py` takes the seasonally adjusted initial-claims series from the December 31, 2025 ALFRED vintage and freezes every held-out weekly claims contract in the archive. The compiler matches the contract's reporting week and inclusive threshold to the advance figure from the preceding week. It converts 572 historical weekly changes into a threshold probability. Prescience actors can use that forecast on the direct evidence channel after observing the release in their feed. The matched run shares starting ballots and schedules with stock. The evaluator also reports the standalone reference-class probability so the effect of the simulation can be measured separately. [ALFRED vintages](https://fred.stlouisfed.org/docs/api/fred/alfred.html)

On four archived weekly claims contracts, matched three-round OASIS runs scored 0.0755 Brier for Prescience and 0.2202 for stock, with three Prescience wins. The shared starting ballots scored 0.0981. Applying Prescience's update rule to the observed stock feeds scored 0.0869. The standalone reference-class forecast scored 0.0504. The comparison covers one related contract series. The historical calibration uses the values available in one dated ALFRED vintage, which includes revisions made by that date.

**Archived belief and TRIBE experiments**

The earlier ranked forecast configs use a `belief` object with `strength`, `neural_weight`, `max_log_odds_shift`, and one `sources` entry per tagged post. Each source supplies its `claim`, `origin`, outcome-blind `log_odds_shift`, `confidence`, and a frozen TRIBE `latent` vector. Actor beliefs start from the shared pre-discussion ballots. This updater deduplicates repeated sources and same-origin claims, discounts similar signals, and records the signed effects. Its report exposes `belief_forecast` alongside the model's post-discussion ballots.

Each completed round writes a hash-linked checkpoint in `prescience_rounds`. The audit reconstructs beliefs from the actual OASIS source observations and checks the checkpoint against the action trace. You can branch one round's fixed candidate sets with `scripts/fork_prescience_round.py --run "$ARM_RUN" --round 0 --variant shuffled --output "$FORK_JSON"`. Use `--job` to export a worker input. Run `scripts/prescience_fork_service.py serve --db "$QUEUE_DB"` on the coordinator and `scripts/prescience_fork_service.py worker --name "$WORKER"` in a separate process. The coordinator accepts jobs as `POST /jobs` with an exported job in the `payload` field and returns results from `GET /jobs/{id}`.

For a retrospective accuracy check, `scripts/evaluate_belief_replay.py` freezes the update strength on development forecasts and scores the resulting beliefs over observed feeds in the live ranked arms. `scripts/run_live_stock_control.py` supplies the stock forecast with the same starting ballots, model, sources, and schedule. The directional gate requires a strictly lower Brier score than stock, the matched text-only belief control, shuffled TRIBE, and the no-discussion prior.

**Bayesian actor profiles**

`scripts/evaluate_bayesian_belief.py --source "$BEAST_DATA" --output "$REPORT"` uses the two data tables at BEAST revision `5f7d400e5271780ae5e92b716dece1536998b236`. It fits a population prior on other participants' early trials and then uses each actor's own early revisions to estimate a posterior over peer reliance. On the 81 participants with a later wave, personalized, shared, and shuffled profiles scored 4.338, 4.718, and 5.334 normalized MAE points. On the independent 222 participants, they scored 4.881, 5.596, and 5.797. These are human advice-taking tests on perceptual estimates. [BEAST data](https://github.com/LucasMolleman/Molleman_Kurvers_vandenBos_EHB2019_BEAST/tree/5f7d400e5271780ae5e92b716dece1536998b236) · [Neural study of direct and social learning](https://elifesciences.org/articles/54051)

To enable this policy on a ranked simulation, add `prescience.belief.bayesian` with the report's `simulation_calibration.reference_peer_weight`, a `source_channels` map labelling every source as `direct` or `peer`, and an `actor_profiles` map from every starting ballot's string actor ID to a 51-value probability distribution from `simulation_calibration.profile_pool`. Hold these assignments fixed across matched repeats. Peer advice and directly sourced evidence must have distinct provenance in the benchmark. The controller weights signed evidence by the corresponding channel at each possible peer weight and averages the resulting event probabilities. It records the expected evidence gain and the probability standard deviation attributable to the profile. The same lineage checks and OASIS feed audit apply to this policy.

Use `--bayesian-comparison` on a configured matched run to report Bayesian and existing beliefs side by side over the same `tribe-ranked` starting ballots and recorded feed. The Bayesian comparison replays that feed during the audit and requires no extra simulation or model calls. The report's `conditions.tribe-ranked.bayesian_forecast` includes the pooled probability, each actor's peer weight and uncertainty, and their probability under the existing updater. Use `--report-only` after adding the outcome record to score both forecasts.

```bash
uv run python scripts/run_matched_twitter.py --fixture --bayesian-comparison --output-dir uploads/bayesian-demo
```

`scripts/evaluate_bayesian_market.py --archive "$KALSHI" --cached "$SOURCE_FORECASTS" --trial "$LIVE_TRIAL" --maps "$ALIGNED_MAPS" --frozen "$BELIEF_CALIBRATION" --human "$HUMAN_REPORT" --output "$MARKET_REPORT"` compares the two belief policies on the frozen Kalshi evidence. The development-selected strength was zero, and both policies scored 0.248367 Brier on the 12-event controlled replay. With strength fixed at 0.5, Bayesian scored 0.223144 and the existing policy scored 0.223328. A shared Bayesian profile also scored 0.223144. On the two archived OASIS events with verified matching starting ballots and a stock run, Bayesian scored 0.139086, the existing updater scored 0.139168, stock scored 0.200694, and the starting ballots scored 0.138889. Treating peer relays as delivery of the same underlying evidence gave the same forecasts. The policy remains experimental.

**Task-fMRI actor encoder**

`scripts/prepare_actor_encoder_data.py --tree "$DATASET_TREE" --cache "$SCAN_CACHE" --output "$TRIALS"` aligns the trust decisions and feedback maps from OpenNeuro ds003745 at revision `95ff4f58ae90d37825c9bb2bf4341db44704146b`. Use the recursive GitHub tree for this revision. The preparation checks the event file and annex map hashes and averages seven predefined MNI regions per feedback trial. `scripts/train_actor_encoder.py --trials "$TRIALS" --output "$CHECKPOINT_DIR"` trains on CUDA and compares participant-held-out predictions. Current offers and the state derived from past feedback predict the next choice. fMRI supervises the state during training. Export validates that the Python runtime reproduces the CUDA probabilities. [OpenNeuro dataset and methods](https://github.com/OpenNeuroDatasets/ds003745)

On 6,947 held-out decisions across 50 people, the fMRI-supervised and behavior-only encoders scored 0.1691 and 0.1727 Brier. The shuffled-fMRI control scored 0.1699 and the linear history model scored 0.1564. The paired interval for real versus shuffled fMRI included zero. The encoder remains a replay option for studying actor state. Market Brier for the encoder is unmeasured.

Add an `encoder` block under `prescience.belief.bayesian` with a JSON `checkpoint` and `histories` keyed by actor ID and peer origin. Each history lists chronological records with binary `high_stake`, an `investment` from zero to one, and binary `reciprocated` feedback. Use feedback available by the run's forecast cutoff. Each peer history produces a 12-value state. The probability difference between the observed history and a balanced-feedback replay of the same choices sets the peer evidence multiplier between 0.5 and 1.5. The audit reports the encoder under `conditions.tribe-ranked.actor_encoder_forecast` beside the existing and fixed Bayesian forecasts on the same OASIS feed.

```bash
uv run python scripts/run_matched_twitter.py --fixture --actor-encoder-demo --output-dir uploads/actor-encoder-demo
```

**Real peer advice and dynamic trust**

`scripts/evaluate_real_advice.py` replays timestamped independent submissions from the Good Judgment Project release 1.0. Use the original `ifps.csv` and four `survey_fcasts.yr*.csv` files. Six early human forecasts provide the starting ballots, and four different human forecasts provide later advice. The experiment holds advice and starting forecasts fixed across policies. Trust uses a symmetric Beta(4, 4) prior for each adviser's directional accuracy and updates only from questions declared closed before the replay cutoff. The frozen control stops learning at the July 2014 split, and the shuffled control assigns the same histories to different advisers. [Good Judgment Project dataset](https://doi.org/10.7910/DVN/BPCDH5)

The update strength was selected on 181 development questions. On 81 held-out questions, starting ballots scored 0.18010 Brier, the fixed Bayesian updater 0.18205, dynamic trust 0.18238, and the fMRI-supervised encoder 0.18185. Loading the encoder on the original Kalshi archived runs gave the same forecasts as fixed Bayesian because those runs provided no independently resolved peer histories.

Pass `--demo-inputs` to export a fixture with the real starting forecasts and advice text for one held-out question. Run it with `--fixture-config .../simulation_config.json --bayesian-comparison --conditions stock tribe-ranked`. The OASIS fixture uses scripted actions and reports the three experimental belief forecasts from the exact same observed feed. Supply `prescience.belief.bayesian.dynamic_trust` as chronological binary results by simulated actor and peer origin to enable the comparison on other configured runs.

**Fixed-exposure neural memory experiment**

`scripts/evaluate_neural_memory.py --synthetic` enumerates a known four-actor probability model to check independent updates and the cost of counting copies as new evidence. The retrospective test uses a frozen experiment directory with `protocol.json`, `development.json`, and `held-out.json`. It compares provenance-only memory, a semantic text encoder, an ordinary multimodal baseline, and real and shuffled TRIBE with the same signed evidence. Use `scripts/collect_neural_memory_evidence.py` to cache outcome-blind source assessments. Run `evaluate_neural_memory.py --predict` with the archive and cortex maps to save predictions, then `--score` with that file after recording outcomes separately. Equal weighting across identical source packs prevents duplicated packs from dominating the score.

Use `collect_neural_memory_evidence.py --controls fixtures/neural_memory_reader_controls.json --checkpoint "$QWEN_DIGEST" --output "$READER_REPORT"` to check the same evidence prompt on known above-threshold, below-threshold, equality, and irrelevant evidence cases.

Give the quota-aware benchmark worker `--ranked-pilot /path/to/prepared-run-directory` to queue a directory containing `pilot-inputs/`. The worker uses the audited stock repeat for the same event and seed, then writes `live-evaluation.md` and `live-evaluation.json` alongside the pilot inputs.

**Event-level forecast evaluation**

List each event once in an evaluation manifest. Give each event three distinct matched-run directories, relative to the manifest. Use `null` for a replicate that has yet to run. Each directory contains the matched runner's `report.json` and the saved ballots for each condition.

```json
{
  "conditions": ["stock", "beta-zero", "prescience"],
  "events": [{
    "event_id": "sample-event",
    "question": "Will the board approve the pilot?",
    "settlement_rule": "Yes if the recorded vote approves the pilot.",
    "matched_runs": ["sample/run-1", "sample/run-2", null]
  }]
}
```

Store resolutions in a separate directory. For a resolved event, `sample-event.json` contains the same `question` and `settlement_rule`, plus `"outcome": 1` for Yes or `"outcome": 0` for No. An absent record stays pending.

```bash
cd backend
uv run python scripts/evaluate_events.py --manifest /path/to/events.json \
  --outcomes-dir /path/to/outcomes --output /path/to/evaluation.json
```

The evaluator saves JSON and prints the Markdown comparison. It averages the six actor ballots per phase for each run, then averages three audited run forecasts before computing event Brier scores. Accuracy uses a Yes threshold of 0.5. Full-set bounds include every enrolled event, including pending events.

**Offline controller replay and β sweep**

From the backend directory, pass the saved controlled condition directories and choose a new report path.

```bash
uv run python scripts/replay_twitter.py /path/to/run/beta-zero /path/to/run/prescience \
  --output /path/to/replay.json --betas 0 1 2
```

The verifier reads the OASIS database in read-only mode, reconstructs source exposures and actor state from the saved inputs, and checks each target, seeded draw, probability, and dispatched action. It reports mismatches by actor and round. The JSON includes verified activations, counts and details of flips relative to β=0, and any rejected runs.

The sweep holds the recorded feeds, candidate eligibility, prior successful reposts, and draws fixed. Its counts describe which repost gates would open on that history. A live rerun can measure how those changed decisions affect later feeds and forecasts.

#### 2. Install Dependencies

```bash
# One-click installation of all dependencies (root + frontend + backend)
npm run setup:all
```

Or install step by step:

```bash
# Install Node dependencies (root + frontend)
npm run setup

# Install Python dependencies (backend, auto-creates virtual environment)
npm run setup:backend
```

#### 3. Start Services

```bash
# Start both frontend and backend (run from project root)
npm run dev
```

**Service URLs:**
- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:5001`

**Start Individually:**

```bash
npm run backend   # Start backend only
npm run frontend  # Start frontend only
```

### Option 2: Docker Deployment

```bash
# 1. Configure environment variables (same as source deployment)
cp .env.example .env

# 2. Pull image and start
docker compose up -d
```

Reads `.env` from root directory by default, maps ports `3000 (frontend) / 5001 (backend)`

> Mirror address for faster pulling is provided as comments in `docker-compose.yml`, replace if needed.

## 📬 Join the Conversation

<div align="center">
<img src="./static/image/QQ群.png" alt="QQ Group" width="60%"/>
</div>

&nbsp;

The MiroFish team is recruiting full-time/internship positions. If you're interested in multi-agent simulation and LLM applications, feel free to send your resume to: **mirofish@shanda.com**

## 📄 Acknowledgments

**MiroFish has received strategic support and incubation from Shanda Group!**

MiroFish's simulation engine is powered by **[OASIS (Open Agent Social Interaction Simulations)](https://github.com/camel-ai/oasis)**, We sincerely thank the CAMEL-AI team for their open-source contributions!

## 📈 Project Statistics

<a href="https://github.com/666ghj/MiroFish">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="static/image/star-history-dark.svg" />
   <source media="(prefers-color-scheme: light)" srcset="static/image/star-history-light.svg" />
   <img alt="666ghj/MiroFish Star History Chart" src="static/image/star-history-light.svg" />
 </picture>
</a>
