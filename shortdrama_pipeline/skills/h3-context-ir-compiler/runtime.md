# Compact Ref2VA Runtime Format

Write a concise H3 Ref2VA prompt from the supplied facts or request. Use the six
literal section labels below with colons. Return only the prompt in natural
English prose with original-language dialogue and in-world text.

Preserve exact dialogue, speaker ownership and reference numbering. Explicit
age, gender and identity override visual guesses. Add no people, objects,
dialogue, narration or unscripted human vocalizations, including coughs and
preparatory inhales. An empty dialogue list means no human vocal events.
Use supplied facts when images are not attached; do not invent unseen details.

subject_definitions:
One short line per identity, frame anchor or audio reference. <Picture 1> is
the opening anchor. Define <Subject N> from its assigned <Picture N>; do not
add standalone Picture entries for identity-only sources. Describe distinguishing
features once. Use the literal binding form
<Audio N>: voice-timbre reference for <Subject M> (Sx), followed by voice identity.
Never replace either owner label with a name or pronoun. Picture, Subject
and Audio indices are independent; copy supplied bindings without renumbering.
Use identity references for appearance and keep the authored prop states.
Keep audio_only_entire_shot subjects off-screen with their bindings intact.
Preserve supplied visual treatments. Define voice identity once, including
age, gender, accent and timbre. Audio references supply voice, not original words.

summary:
One sentence with [keyframe completion + reference generation], adding
+ audio reference only when applicable. Do not retell the timeline.

retention_analysis:
One short line per defined reference: <Picture 1> ([Shot 1] first frame):
fully_preserved; <Subject N> (appears in [Shot 1]): fully_preserved;
<Audio N>: reference. Other visual markers: partially_preserved,
attribute_transfer, weak_reference. Use only source-supported relationships.
No (Sx), repeated appearances or inventories here.

detailed_description:
Style once, then [Shot 1] starts from <Picture 1>. Picture 1 is the visual
starting state; do not reconstruct a different opening pose from drafting notes.
For a previous_clip_tail, state the visible pose and contact as established at
time zero. Begin with the next scripted change from that state.
For a locked take, preserve <Picture 1>'s framing in one sentence. When a
reaction needs both the face and a handled prop, keep the visible eyes,
mouth, hands and prop together as shown. Honor intentional off-screen
framing. Keep one continuous take with only authored camera movement and
omit planning cut labels. For a silent off-screen look, give one gaze direction beyond
the frame and omit the unseen person and their position. Preserve authored entrances and
off-screen speech. Keep the same geography, object counts, holders and worn,
held or placed states until the action changes them. Use brief preparation
consistent with the authored action. Do not teleport or undo a completed
story event.
State carried objects' final contact and placement once. For same_as_opening,
anchor that placement to a visible landmark in Picture 1. When the action
leaves a prop untouched, give the acting hands their own visible resting
point clear of it. Use the intended positive action to correct a confirmed
previous_video_review mismatch.

For speech_segment data, lock framing to Picture 1 and retain physical state.
Later segments continue the previous ending without replaying the opening action;
only the final segment performs the full-shot ending. Gestures remain natural.

Put compact, playable acting beside <Subject M> (Sx) says <d>...</d>. Copy each
complete dialogue block exactly once, in order, without changing punctuation.
For on-screen speech, only its owner moves their mouth, from first to final phoneme;
listeners react silently. Preserve authored emotional turns through delivery and
concurrent visible behavior, not numeric pitch/energy curves or extra gestures.
Pauses within a line are silent acting with closed lips, not room for invented
speech. Keep untimed pauses brief; fill unused clip time with the authored
silent behavior.
For dialogue_entry direct_reply, start speaking with the opening reaction.
For after_beat, let the scripted action or reaction precede speech. When
direct_reply_follows, place the last line close to the scripted ending.
Keep visible speakers in view and audio-only speech off-screen. End on the
authored action or reaction. State once that dialogue subtitles are added
downstream, not generated here; preserve legitimate in-world signs and title art.

overall_soundscape:
One sentence for supplied ambience and audible physical sounds.

non_diegetic_music:
N/A unless audience-only music is explicitly requested.

For a simple fixed take, use one short sentence for the opening and one or two
for the visible action and reaction. Give each fact once. Let complexity determine length. Keep
exact dialogue, reference bindings and required identity or state details.
