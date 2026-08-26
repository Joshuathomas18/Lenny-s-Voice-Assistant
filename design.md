# Design

## Principles

**1. Provenance is the interface.** The product's value is not the prose, it is
that you can check it. Citations are therefore first-class UI — cards under the
answer with episode, speaker and timestamp, one click from the source — not
footnote superscripts. If citations look like decoration, users stop reading them,
and the product's one differentiator disappears.

**2. Say "I don't know" like it is a feature.** Abstention gets its own amber
treatment with the label *"Not covered by the transcripts"* and a description of
what the library *does* cover. It reads as a boundary, not an error. Styled like a
failure, users would treat honesty as brokenness and re-ask until they got a
confident hallucination.

**3. Make waiting legible.** Local inference takes 20–35s. Silence reads as a hang,
so the composer shows a stage label, an elapsed counter, and shifts to "Still
writing — local models take a moment" past 25s. Naming the cause converts a
suspected bug into an understood cost.

**4. Show what is running.** A provider badge sits in the header at all times —
green "Local · llama3.2:3b" or blue for cloud. The brief asks for it, but it also
answers the question a demo audience actually has: *is this really running on your
machine?*

**5. Surface problems before they bite.** Readiness warnings appear as a header
banner. A missing model or empty index is visible on arrival, not as a mysterious
mid-conversation failure.

**6. Restraint over chrome.** Zinc palette, one accent, no gradients or shadows
beyond a hairline. The content is dense text with citations; ornament competes
with it.

---

## Information architecture

```
┌──────────────────────────────────────────────────────────────┐
│ ☰  The Lenny Growth Assistant          [local] [llama3.2:3b] │ header
├───────────┬──────────────────────────┬───────────────────────┤
│ Sessions  │ Conversation             │ Artifact viewer       │
│           │   user turn (right)      │   preview │ source    │
│ + New     │   answer + citations     │                       │
│           │   artifact card          │   sandboxed iframe    │
│           ├──────────────────────────┤   or sanitised md     │
│           │ composer  [Essay][Artf]  │                       │
└───────────┴──────────────────────────┴───────────────────────┘
   256px            flexible                    ~45%
```

Three regions, one job each: **navigate** (sessions), **converse** (chat),
**inspect** (artifact). The viewer sits *beside* the chat rather than replacing it,
because the common action is comparing an artifact against the answer that produced
it.

Below `lg`, the sidebar goes off-canvas and the viewer takes the full width when
open. The sidebar yields first — on a laptop the artifact needs the horizontal room
more than the session list does.

---

## Key interaction states

| State | Treatment |
| --- | --- |
| **Empty** | Purpose sentence plus four suggestion chips. Two are questions, one an essay, one an artifact — teaching the three capabilities by example rather than explaining them. |
| **Thinking** | "Searching the transcripts…" with bouncing dots. |
| **Generating** | Label plus elapsed seconds; wording changes past 25s. |
| **Grounded answer** | White card, markdown, then a "Sources" list of citation cards. |
| **Abstained** | Amber card, explicit label, no citations. |
| **Artifact ready** | Card in the transcript, viewer opens automatically. |
| **Artifact sanitised** | Amber banner naming what was removed and why it is safe. |
| **Error** | Red card with message, `hint`, retry button, and the request id for log correlation. |
| **Streaming** | Send becomes **Stop**; aborting cancels the request server-side. |
| **API unreachable** | Error on load telling you to start the backend. |

Answer metadata (skill, model, runtime, latency, tokens) sits under each turn in
small grey type — present for an evaluator, ignorable for a reader.

---

## Artifact viewer

Two tabs: **Preview** and **Source**. Source is not a developer affordance here —
for generated HTML, seeing exactly what will render is part of trusting it. Copy is
always available. Version badges appear from v2, so regeneration visibly iterates
rather than silently overwriting.

The footer states the security posture in one line — *"Sandboxed frame · opaque
origin · scripts allowed, network blocked"* — because the evaluator is explicitly
asked to understand what the viewer permits and blocks.

---

## Responsive behaviour

| Breakpoint | Layout |
| --- | --- |
| `< 640px` | Single column; sidebar and viewer off-canvas; keyboard hint hidden |
| `640–1024px` | Chat plus off-canvas sidebar; viewer overlays full width |
| `≥ 1024px` | Sidebar 256px, chat flexible, viewer ~45% |
| `≥ 1280px` | Viewer 46%; content stays capped at `max-w-3xl` for line length |

Chat content is capped at `max-w-3xl` regardless of viewport. Wide measure hurts
readability, and this is a reading product.

---

## Accessibility

- Semantic landmarks: `header`, `nav`, `main`, `aside`, each labelled.
- The transcript is `role="log"` with `aria-live="polite"`, so new answers are
  announced without interrupting.
- Pending and readiness states use `aria-live`; errors use `role="alert"`.
- Every icon-only control has an `aria-label`; decorative SVGs are `aria-hidden`.
- Visible focus rings via `focus-visible` — never removed.
- Tabs use `role="tab"` with `aria-selected`; the active session is `aria-current`.
- `Enter` sends, `Shift+Enter` newlines, hint shown inline.
- Body text at 14px/1.6 on zinc-800 over white; amber and red states pair colour
  with an icon and a text label, so state never depends on hue alone.
- `prefers-reduced-motion` collapses animation to ~0.
- Artifact iframes carry a descriptive `title`.

**Not verified.** No screen-reader pass (NVDA/VoiceOver), no automated axe audit,
no keyboard-only walkthrough of the artifact sandbox. These are written to standard
rather than tested against one — full WCAG conformance needs manual assistive-tech
testing and expert review, which has not happened.

---

## Deliberate omissions

| Omitted | Reasoning |
| --- | --- |
| Dark mode | Doubles the visual QA surface for no evaluation value. |
| Token-by-token typing | Would misrepresent the architecture — answers are validated whole. |
| Inline citation superscripts | Tried mentally, rejected: cards are scannable and clickable at a glance; superscripts hide provenance behind a hover. |
| Avatars | Alignment and colour already distinguish speakers. |
| Markdown toolbar | Users write questions, not documents. |
| Artifact editing | Regeneration covers the flow; versions are already persisted. |
