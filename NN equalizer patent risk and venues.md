# Two levers keep your corrector outside Marvell

**Bottom line up front:** As far as this research reaches, the Residual Neural Corrector (RNC) is **neither blocked by a patent nor anticipated by a publication** — but the finding rests on two specific claim limitations, not on the idea being generically new. The single biggest threat is **Marvell's US11570023** (and its close sibling **US12166595B2**), a granted family of non-linear/neural-network equalizer patents for high-speed links. Both independents are gated on a narrow adaptation method — minimizing cross-entropy between the output symbol and its log-likelihood ratio (LLR) — and on a neural-network input of "digitized samples" of the data channel ([US11570023](https://patents.google.com/patent/US11570023); [US12166595](https://patents.google.com/patent/US12166595)). The RNC appears to sit outside both independents on two levers: its network reads the **FFE/DFE residual**, not raw channel samples, and it adapts by **MSE on that residual**, not cross-entropy on LLRs. No paper in the reachable literature trains a feed-forward NN on a retained wireline FFE/DFE residual as a low-latency complement; the nearest works each miss at least one axis ([NeuralEQ, arXiv 2308.02133](https://arxiv.org/pdf/2308.02133)). For publishing to hardware companies, the practical path is **arXiv now (free, stakes priority), a DesignCon talk as the industry play (realistically the 2028 cycle), and one affordable open-access journal for a citable line** — with the honest caveat that true wireline-silicon prestige still lives at IEEE ISSCC/JSSC and has no non-IEEE equal.

## This is threat-scoping, not a freedom-to-operate opinion

**Read this first.** Everything below surfaces and scopes threats. It is **not** a freedom-to-operate (FTO) opinion and not legal advice. Whether any Marvell claim actually *reads onto* the RNC is an infringement determination that depends on formal claim construction, the full file wrapper, and the exact, final RNC design — work only a qualified patent attorney can do. The claim text here was pulled from Google Patents by automated fetch, which caps quotation length, so full verbatim claim sets were not read end to end ([US11570023](https://patents.google.com/patent/US11570023)). Treat the two "levers" as design directions worth protecting, not as a clearance. Likewise, filing a provisional or choosing a priority strategy is a legal decision, not something to settle from this report.

## Marvell's three patents are the only credible assertion threat

Marvell (inventor Nitin Nangare, assignee Marvell Asia Pte Ltd) holds a **three-patent family** of granted US patents on non-linear/NN equalizers for high-speed channels, all active with expiry around 2041–2042 ([US11570023](https://patents.google.com/patent/US11570023); [US12166595](https://patents.google.com/patent/US12166595); [US12284059](https://patents.google.com/patent/US12284059)). This is the realistic risk surface — not the academic literature, and not the other vendors.

**A correction to carry forward:** the three are distinct grants, not one patent and its application. **US11570023 is a separately granted sibling**, not the publication of US12284059. The true pre-grant publication of **US12284059B1 is US20220385374A1** ([US12284059](https://patents.google.com/patent/US12284059)).

The three patents, as the independent claims actually read:

- **US11570023 — "Non-linear neural network equalizer for high-speed data channel."** Priority **2020-11-11**, filed 2021-02-02, **granted 2023-01-31**, Active. Its independents (receiver, method, means-plus-function) recite a non-linear equalizer on digitized channel samples plus decision and adaptation circuitry, and all three additionally require adaptation that minimizes **"cross-entropy between the respective output symbol and the log-likelihood ratio."** Neural network, FFE/DFE, and front-end filter live only in *dependent* claims ([US11570023](https://patents.google.com/patent/US11570023)).
- **US12166595B2 — "Ethernet physical layer transceiver with non-linear neural network equalizers."** Priority **2021-01-25**, **granted 2024-12-10**, Active (~2042 expiry); pre-grant pub US20220239510A1. Claim 1 adapts filter parameters **"based on cross-entropy between a respective multi-bit symbol and a log-likelihood ratio."** Its description pairs a reduced-complexity MLP with a DFE — the single closest architectural analog to the RNC — but that pairing is description, not an independent-claim limitation. EU counterpart **EP4282078A1** adds European exposure ([US12166595](https://patents.google.com/patent/US12166595); [EP4282078A1](https://data.epo.org/gpi/EP4282078A1)).
- **US12284059B1 — "Non-linear neural network equalizer for high-speed data channel."** Priority **2021-02-08**, **granted 2025-04-22**, Active (~2042 expiry). Its independent is narrowed differently: the equalizer must include a front-end filter **"configured to combine some of the inputs from the digitized samples"** feeding a non-linear portion on the reduced set — a dimensionality-reduction structure. Cross-entropy appears only in dependents 8 and 18 ([US12284059](https://patents.google.com/patent/US12284059)).

**The two levers that put the RNC outside those independents** (as scoping, not clearance):

1. **Input = the residual, not raw channel samples.** US11570023 and US12284059 recite the NN input as "digitized samples of signals on the data channel." The RNC's network reads the **FFE/DFE error/residual** — a processed signal, not raw channel samples. Whether "signals on the data channel" would be construed to swallow a post-FFE residual is exactly the claim-construction question for counsel ([US11570023](https://patents.google.com/patent/US11570023); [US12284059](https://patents.google.com/patent/US12284059)).
2. **Adaptation = MSE on the residual, not cross-entropy on LLRs.** The US11570023 and US12166595 independents *require* cross-entropy/LLR adaptation. An RNC adapted by **MSE (or sign-LMS) on the residual** falls outside that core limitation as written ([US11570023](https://patents.google.com/patent/US11570023); [US12166595](https://patents.google.com/patent/US12166595)).

One thing that is **not** a design-around: "works alongside FFE/DFE." None of the Marvell independents requires the NN to *replace* a linear equalizer, and dependent claims expressly contemplate a companion DFE. Co-existence buys nothing on its own; the input signal and the adaptation objective do the work ([US11570023](https://patents.google.com/patent/US11570023)). The levers also hinge on design choices the assignment leaves open — is the NN input *only* the residual, or residual plus tapped channel samples? what is the loss? If the RNC later adopts cross-entropy on LLRs (common in PAM4 soft-decision receivers), the US11570023/US12166595 threat rises sharply. Confirm both with the design team.

Marvell is also willing to litigate: it is the petitioner in **IPR2025-01220** against a Credo SerDes patent (not an NN patent, but a signal of aggressive enforcement among SerDes vendors), which raises the practical — as opposed to paper — risk of its two NN grants ([IPR2025-01220](https://ai-lab.exparte.com/case/ptab/IPR2025-01220/doc/1001)).

**Threat ranking:**

| Rank | Patent | Threat | Why |
|---|---|---|---|
| 1 | **Marvell US11570023** | **High** | Broadest independent (any non-linear equalizer on digitized channel samples + decision circuitry), but gated by cross-entropy/LLR adaptation. Materializes only if the RNC adapts via cross-entropy on LLRs ([link](https://patents.google.com/patent/US11570023)) |
| 2 | **Marvell US12166595B2** | **High if shipped in an Ethernet PHY** | Same cross-entropy/LLR gate; "Ethernet physical layer transceiver" framing; EU exposure via EP4282078 ([link](https://patents.google.com/patent/US12166595)) |
| 3 | **Marvell US12284059B1** | **Medium** | Requires a front-end filter that *combines/reduces* digitized-sample inputs; an RNC on a residual input that skips that step likely avoids it ([link](https://patents.google.com/patent/US12284059)) |
| 4 | All others | **Low / none** | See below |

**The holders who do not matter.** **Intel US10084620B1** (NN-based high-speed links, 2017 priority) is **"Expired – Fee Related" — unenforceable** ([US10084620](https://patents.google.com/patent/US10084620)). **Xilinx/AMD US11423303B1** is a settings-prediction method — ML that predicts CTLE/DFE tap/AGC settings offline, **not an in-path NN** ([US11423303](https://patents.google.com/patent/US11423303)). **MediaTek US12237949B2** is a conventional multi-stage **FFE/DFE, not a neural network** ([US12237949](https://patents.google.com/patent/US12237949)). Broadcom/Avago, Huawei, and TI hold large *general* SerDes-equalization estates built on classical DFE/FFE, with no NN-in-path claims surfacing; that landscape dataset explicitly excludes neural/ML equalizers ([Patsnap landscape](https://eureka.patsnap.com/resources/blog/rd-blog/high-speed-serdes-equalization-patent-landscape/)). One to keep an eye on is small-entity **Ntwine LLC US11990922B2** (NN-based detection) — its independent claim was not reachable, and a non-operating holder has a different assertion profile ([US11990922](https://patents.google.com/patent/US11990922)).

## Four disclosures can invalidate an overbroad NN-equalizer claim

If a Marvell (or anyone's) claim were ever construed broadly enough to reach the RNC, the strongest defensive response is that **NN equalizers that clean up what a linear filter leaves behind are decades old**. Four disclosures carry that weight:

- **Fujitsu US5272723A — "Waveform equalizer using a neural network."** Priority **1990-04-26**, granted 1993-12-21, **Expired**. It discloses a sampling unit plus a **tapped-delay-line** feeding a **NN equalization unit that removes nonlinear distortion a conventional transversal adaptive filter cannot handle** — conceptually the RNC's own "linear stage handles linear ISI, NN cleans the residual" split, disclosed in 1990. Quote: **"A waveform equalizer for equalizing a distorted signal"** ([US5272723](https://patents.google.com/patent/US5272723)). This is the single best defensive citation.
- **Bellcore/Telcordia US5504780A — "Adaptive equalizer using self-learning neural network."** Priority **1994-01-06**, granted 1996-04-02, **Expired**. Independent claims recite **"a self-learning neural network having an input layer of neurons,"** contrasted in the spec with conventional LMS/Kalman adaptive equalizers ([US5504780](https://patents.google.com/patent/US5504780)).
- **Intel US10084620B1 (2017 priority).** Expired and so unenforceable, but a clean 2017 disclosure of a NN receiver that resolves bits from sampled waveform points; its description says the NN **"is used to replace the EQ mechanism."** Strong prior art against any competitor claim that tries to read broadly on "NN resolves a symbol from samples" ([US10084620](https://patents.google.com/patent/US10084620)).
- **Widrow (1988), "Neural Nets for Adaptive Filtering."** Widely-cited non-patent prior art linking neural nets to adaptive-filter/equalizer functions ([Widrow 1988](https://isl.stanford.edu/people/widrow/papers/j1988neuralnets.pdf)).

The practical reading: a *bare* "NN equalizer" claim is hard to defend given this art, which is precisely why the modern grants (Marvell included) survive only by adding narrow limitations — cross-entropy/LLR adaptation, an input-combining front end. Those limitations are where the design-arounds live, and this old art is the backstop if a claim is stretched past them.

## No publication anticipates the exact four-axis combination

The specific construction — **electrical wireline PAM4, NN trained on the linear FFE/DFE residual/error, as a feed-forward low-latency *complement* (not a replacement)** — appears **genuinely unpublished** in the reachable literature as of December 2026. No single source hits all four axes. The shortlist a reviewer or opponent could raise, and the exact gap in each:

- **NeuralEQ (arXiv 2308.02133).** The strongest same-domain hit: wireline PAM4, feed-forward, pipelineable. **Gap:** it *replaces* FFE/DFE and mimics the forward-backward (MAP) algorithm, trained with cross-entropy on received samples — not on a linear-EQ residual. It lands on the wrong side of "complement vs replace" ([NeuralEQ, arXiv 2308.02133](https://arxiv.org/pdf/2308.02133)).
- **Optical LSTM-behind-FFE (AIMS Electronic Eng. 2024).** The strongest *topology* analog — an LSTM sits "just behind the traditional feed-forward equalizer" and takes the FFE output through delay taps. **Gap:** optical IM/DD, recurrent (not feed-forward), trained as a PAM4 classifier rather than on the FFE residual, no latency reported ([AIMS 2024](https://aimspress.com/aimspress-data/electreng/2024/4/PDF/electreng-08-04-019.pdf)).
- **LMMSE-initialized NN (arXiv 2411.01517, Nov 2024).** The nearest conceptual cousin — a NN bootstrapped from a linear-equalizer solution, PAM4, feed-forward. **Gap:** it is *initialized from* LMMSE taps, not *trained on* the LMMSE residual; the channel is an unspecified AWGN ISI channel (not wireline); and it targets the MAP equalizer's LLRs ([arXiv 2411.01517](https://arxiv.org/html/2411.01517v1)).
- **FFNE / Berkeley Kunmo Kim thesis (arXiv 2606.08313).** Matches wireline, feed-forward, low-latency, and the precursor-ISI focus — explicitly cancelling the first precursor and postcursor ISI the DFE cannot touch. **Gap:** it is **rule-based, not a neural network** ([FFNE, arXiv 2606.08313](https://arxiv.org/abs/2606.08313)).

The residual-training axis is the genuinely distinguishing feature: nothing in the electrical-wireline literature searched uses it, no wired-link paper frames itself as residual-learning/boosting/error-feedback on top of an FFE/DFE, and no NN paper is narrowly scoped to the DFE's precursor-ISI blind spot — that problem is addressed only classically ([Berkeley EECS TR 2025/32004](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/32004.html)). **Honest caveat:** this is where the search is shallowest. **DesignCon and other industry proceedings are not web-indexed**, and paywalled IEEE Xplore / Optica full texts and one bot-blocked Melbourne cascade-RNN paper were not fully read. A targeted DesignCon + IEEE Xplore full-text pass is the one step that could still surface an anticipating disclosure; until it is done, do not claim absolute novelty.

## One unverified patent, and the pending applications you cannot see

Two blind spots remain, and both should be named to the reader rather than papered over.

**US12470440 / EP4376366 — "Channel equalization device and method, and computer-readable storage medium."** This surfaced in an NN-equalizer search, and its "device + method + storage-medium" drafting is the classic pattern of an ML/AI equalizer filing. Its assignee (**possibly Samsung**) and claim scope could **not be verified** — the Google Patents and gazette fetches failed. This is the most important loose end to run down, because an unread claim set could change the risk picture ([EP4376366](https://patents.google.com/patent/EP4376366A1/de); [US12470440 PDF](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12470440)).

**Marvell continuation status is unconfirmed.** None of the three family members was checked for a *live continuation* still pending at the USPTO. A pending continuation can issue with new — possibly broader — claims drafted with full knowledge of the competitive landscape, which is a materially different risk than the granted claims analyzed here. The Marvell Asia assignee list and the USPTO file wrappers would resolve it ([Justia: Marvell Asia Pte Ltd](https://patents.justia.com/assignee/marvell-asia-pte-ltd)).

**And the structural blind spot: pending applications under the 18-month publication wall are invisible.** No dedicated pending-application search was completed for Nvidia/Mellanox, Credo, Alphawave, Synopsys, Cadence, Broadcom, or Samsung. Unpublished filings from any of them are an unquantified risk that no amount of public searching can close — only time (publication) or a professional watch service can.

## Publish on arXiv now, aim a DesignCon talk at the vendors

No single venue both reaches hardware companies and gives a citable credential, so the right answer is a combination. Separate the two jobs.

**Industry-facing (goal: get noticed by SerDes/PHY engineers).** **DesignCon is the single best non-IEEE venue for this exact goal.** It runs across **14 tracks** with a curriculum set by a **Technical Program Committee of 95+ industry professionals**, and its audience is precisely the chip, board, and system design engineers at the target vendors ([DesignCon overview](https://designcon.com/conference-overview)). Its tracks explicitly name **"SerDes equalization"** and **"machine learning for behavioral modeling and design automation"** — a direct hit. You submit a Call for Abstracts; a technical-paper slot is a **45-minute session requiring a full paper of up to 25 pages**, reviewed on quality, relevance, impact, and originality, with **no commercial content**, and **first-time/early-career lead authors can be assigned a TPC mentor after acceptance** ([DesignNews](https://www.designnews.com/electronics/submissions-are-open-speak-designcon-2024)). There is also a **"40 Under 40"** program that favors an early-career author ([DesignNews: 40 Under 40](https://www.designnews.com/electronics/designcon-seeks-40-under-40-engineers-for-2027-recognition-program-in-high-speed-electronics)). Expo admission is cheap (**$39 through Feb 1, 2027, $199 onsite**); the full conference-pass price was unposted at fetch time ([DesignCon FAQ](https://www.designcon.com/faqs/)). **Two honest caveats:** DesignCon 2027 runs Feb 2–4, 2027, and its abstract deadline is historically ~mid-year prior, so the **2027 cycle is very likely already closed — target DesignCon 2028**; and DesignCon buys *exposure, not an indexed citation* (whether its papers are peer-reviewed or indexed is not stated, and practitioner knowledge is that they are distributed to attendees, not indexed as academic literature) ([DesignCon overview](https://designcon.com/conference-overview)).

Two other industry venues, for completeness: **OFC** is large and industry-heavy (**~16,000 attendees in 2026**; 2027 is March 7–11) but **optical-centric and IEEE-co-sponsored** (Optica + IEEE Communications + IEEE Photonics), so it is worth it *only with an optical/datacom framing* and is not a true non-IEEE escape ([IEEE Photonics: OFC 2026](https://ieeephotonics.org/announcements/ofc-2026-delivers-a-high-impact-week-marked-by-breakthrough-announcements-strong-attendance-and-global-momentum-in-ai-infrastructure-and-optical-networking/); [OFC topic categories](https://www.ofcconference.org/home/submit-papers/topic-categories)). **OIF** is where SerDes electrical interfaces are literally standardized (CEI-112G and successors), but it is a **paid-membership consortium that produces Implementation Agreements, not papers** — a credibility signal and a read on what vendors care about, not a publishing route ([OIF overview](https://en.wikipedia.org/wiki/Optical_Internetworking_Forum)).

**Academic/citable (goal: a line on the CV that is indexed).** The affordable, reputable options and their 2024 rates:

| Venue | Cost | Fit | Note |
|---|---|---|---|
| **arXiv** | Free | Reach + priority | eess.SP (+ cs.AR for the RTL phase); not peer-reviewed, not a credential by itself ([arXiv](https://arxiv.org/list/eess.SP/2025-08)) |
| **Optics Express** | **$2,375 CC BY** (≤15 pp) | Reputable, fast, fully OA | Best peer-reviewed pick — **only with an optical framing** ([Optica charges](https://opg.optica.org/content/author/portal/item/pub-charge-2023/)) |
| **MDPI Electronics** | **~CHF 2,400 (~$2,600–2,700)** | Indexed, fast (median 15 days to first decision) | Cheap fallback for a purely electrical result; CiteScore 7.0, but mild reputational discount and little SerDes-silicon readership ([MDPI Electronics APC](https://www.mdpi.com/journal/electronics/apc)) |
| **JOCN** | **$2,330 CC BY** | Optical/datacom | Co-published by IEEE + Optica, so only half a non-IEEE venue ([Optica charges](https://opg.optica.org/content/author/portal/item/pub-charge-2023/)) |
| **Nature family** | **$7,350 (Nat. Comms); ~$2,850 (Sci. Reports)** | Out of scope/budget | Nature Communications/Electronics are unaffordable and too applied for their "broad significance" bar; Scientific Reports is affordable but near-zero SerDes readership ([CASRAI: Nat. Comms](https://casrai.org/guides/nature-communications-publication-fees); [Sci. Reports](https://casrai.org/guides/scientific-reports-publishing-fee)) |

**The ranked path:**

1. **arXiv preprint now (free).** Stakes a public, dated priority and gives a Google-discoverable link to send to company engineers and post on LinkedIn. Do this first ([arXiv](https://arxiv.org/list/eess.SP/2025-08)).
2. **DesignCon talk — the industry play.** This is where the named vendors' SI/SerDes engineers physically are; the CFA covers SerDes equalization and ML modeling, and there is a mentor track for first-time authors. Aim at the **2028 cycle** (the 2027 CFA is almost certainly closed). Understand it is exposure, not a citation ([DesignCon overview](https://designcon.com/conference-overview)).
3. **One peer-reviewed journal for the citable credential.** Optics Express (~$2.4k) if the result can be framed for optical/datacom PAM4; otherwise MDPI Electronics (~$2.6k) as the cheap indexed fallback, accepting the mild reputational discount.

**The honest IEEE caveat.** Avoiding IEEE entirely is fine for the current software/simulation stage and for industry exposure — but state-of-the-art wireline PAM4 SerDes and ADC-DSP receiver silicon is published at **IEEE ISSCC and in JSSC**, by exactly the companies being targeted (e.g., an IBM 8-bit 56 GS/s time-interleaved ADC in 4 nm CMOS; Toronto and UCLA groups in JSSC) ([IBM Research](https://research.ibm.com/publications/an-8-bit-56gss-64x-time-interleaved-adc-with-bootstrapped-sampler-and-class-ab-buffer-in-4nm-cmos); [Toronto JSSC](https://www.eecg.utoronto.ca/~tcc/Wang_JSSC19.pdf)). **There is no true non-IEEE equivalent for silicon prestige.** So once there is RTL or silicon, do not pretend a non-IEEE package beats an ISSCC/JSSC result — go hybrid and keep IEEE on the table for the silicon paper.

## What to do before you rely on any of this

1. **Get a patent attorney's FTO / claim-chart review of the Marvell family** (US11570023, US12166595B2, US12284059B1) against the final RNC — especially the two levers (residual input; MSE-not-cross-entropy adaptation). This report scopes; only counsel clears.
2. **Run a full-text IEEE Xplore + DesignCon proceedings pass** on terms like "residual neural equalizer," "neural post-equalizer SerDes," and "hybrid FFE DFE neural network wireline PAM4." This is the one gap that could still surface an anticipating disclosure.
3. **Verify US12470440 / EP4376366** (assignee and claim scope — possibly Samsung) and **check for live Marvell continuations** via Justia and the USPTO file wrappers.
4. **Decide, with counsel, whether to file a provisional and/or post the arXiv preprint to stake priority** before any public disclosure. Filing and patent strategy are themselves legal decisions.

## Conclusion

The useful reframe is that the RNC's safety and its novelty rest on the *same* two choices. Feeding the network the FFE/DFE residual and adapting it by MSE is simultaneously what appears to carry it outside the Marvell independents and what no publication in the reachable literature has done — the design-around and the contribution are one and the same. That is a comfortable place to be, because it means the architectural decisions that make the work publishable are also the ones that make it defensible, provided the design does not drift toward cross-entropy/LLR adaptation on raw channel samples.

What should not be mistaken for comfort is the quality of the "no" answers. "No blocking patent" is bounded by granted, published, English-language claims that were read from length-capped fetches — it says nothing about pending continuations or the 18-month publication wall. "No anticipating paper" is bounded by what is web-indexed and unpaywalled — DesignCon, the venue most likely to hold a competing industry disclosure, is exactly the corpus the search could not read. The two levers and the ranked publication path are actionable today; the clearance behind them is not final until an attorney and a full-text pass close those two specific gaps.

## Sources

**Patents — Marvell family (primary threat)**
- US11570023, "Non-linear neural network equalizer for high-speed data channel" (Marvell) — https://patents.google.com/patent/US11570023
- US12166595B2, "Ethernet physical layer transceiver with non-linear neural network equalizers" (Marvell) — https://patents.google.com/patent/US12166595
- US12284059B1, "Non-linear neural network equalizer for high-speed data channel" (Marvell; pre-grant pub US20220385374A1) — https://patents.google.com/patent/US12284059
- EP4282078A1 (Marvell EU counterpart of US12166595) — https://data.epo.org/gpi/EP4282078A1
- IPR2025-01220, Marvell v. Credo petition (litigation signal) — https://ai-lab.exparte.com/case/ptab/IPR2025-01220/doc/1001
- Justia: Marvell Asia Pte Ltd assignee (for continuation check) — https://patents.justia.com/assignee/marvell-asia-pte-ltd

**Patents — low/non-threat holders**
- US10084620B1 (Intel, expired — also defensive prior art) — https://patents.google.com/patent/US10084620
- US11423303B1 (Xilinx/AMD, settings-prediction) — https://patents.google.com/patent/US11423303
- US12237949B2 (MediaTek, conventional FFE/DFE) — https://patents.google.com/patent/US12237949
- US11990922B2 (Ntwine LLC, NN detection) — https://patents.google.com/patent/US11990922
- Patsnap SerDes-equalization patent landscape — https://eureka.patsnap.com/resources/blog/rd-blog/high-speed-serdes-equalization-patent-landscape/

**Patents — unverified lead**
- EP4376366A1 / US12470440 (possibly Samsung; claims unretrieved) — https://patents.google.com/patent/EP4376366A1/de · https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12470440

**Defensive prior art**
- US5272723A, "Waveform equalizer using a neural network" (Fujitsu, 1990) — https://patents.google.com/patent/US5272723
- US5504780A, "Adaptive equalizer using self-learning neural network" (Bellcore, 1994) — https://patents.google.com/patent/US5504780
- Widrow (1988), "Neural Nets for Adaptive Filtering" — https://isl.stanford.edu/people/widrow/papers/j1988neuralnets.pdf

**Publication anticipation**
- NeuralEQ, arXiv 2308.02133 — https://arxiv.org/pdf/2308.02133
- Optical LSTM-behind-FFE post-equalizer, AIMS Electronic Eng. 2024 — https://aimspress.com/aimspress-data/electreng/2024/4/PDF/electreng-08-04-019.pdf
- LMMSE-initialized NN, arXiv 2411.01517 — https://arxiv.org/html/2411.01517v1
- FFNE / Berkeley Kunmo Kim thesis, arXiv 2606.08313 — https://arxiv.org/abs/2606.08313
- Berkeley EECS TR 2025/32004 (precursor-ISI, rule-based) — https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/32004.html

**Publication venues**
- DesignCon conference overview — https://designcon.com/conference-overview
- DesignCon FAQ (pricing) — https://www.designcon.com/faqs/
- DesignNews: DesignCon submissions / mentor track — https://www.designnews.com/electronics/submissions-are-open-speak-designcon-2024
- DesignNews: DesignCon 40 Under 40 — https://www.designnews.com/electronics/designcon-seeks-40-under-40-engineers-for-2027-recognition-program-in-high-speed-electronics
- IEEE Photonics Society: OFC 2026 (sponsorship) — https://ieeephotonics.org/announcements/ofc-2026-delivers-a-high-impact-week-marked-by-breakthrough-announcements-strong-attendance-and-global-momentum-in-ai-infrastructure-and-optical-networking/
- OFC topic categories — https://www.ofcconference.org/home/submit-papers/topic-categories
- Optical Internetworking Forum (OIF) — https://en.wikipedia.org/wiki/Optical_Internetworking_Forum
- Optica publication charges — https://opg.optica.org/content/author/portal/item/pub-charge-2023/
- MDPI Electronics APC — https://www.mdpi.com/journal/electronics/apc
- CASRAI: Nature Communications fees — https://casrai.org/guides/nature-communications-publication-fees
- CASRAI: Scientific Reports fee — https://casrai.org/guides/scientific-reports-publishing-fee
- arXiv eess.SP — https://arxiv.org/list/eess.SP/2025-08
- IBM Research: 56 GS/s ADC in 4 nm (IEEE ISSCC/JSSC caveat) — https://research.ibm.com/publications/an-8-bit-56gss-64x-time-interleaved-adc-with-bootstrapped-sampler-and-class-ab-buffer-in-4nm-cmos
- Toronto JSSC paper — https://www.eecg.utoronto.ca/~tcc/Wang_JSSC19.pdf
