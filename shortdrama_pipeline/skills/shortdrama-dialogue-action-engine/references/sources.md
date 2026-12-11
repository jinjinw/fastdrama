# Sources and adaptation notes

This production skill was written for this pipeline from general dramatic principles. It uses no generated-candidate sampling and copies no protected dialogue or story expression.

- ZenStory `short-drama-write` and `dialogue-craft`: character agendas, dialogue as action, counter-tactics, power consequences, and worldview-based voice design. MIT license.
  - https://github.com/zenstory-ai/drama-skills/tree/main/skills/short-drama-write
  - https://github.com/zenstory-ai/drama-skills/blob/main/LICENSE
- `ai-film-skills` screenplay writing core: causal action, ordinary-speech response, and the requirement that a reply answer what the character actually heard. Apache-2.0 license.
  - https://github.com/62656456/ai-film-skills/blob/main/skills/director-agent/references/screenplay-writing-core.md
  - https://github.com/62656456/ai-film-skills/blob/main/LICENSE
- `stephen-chow-skill` comedy mechanism framework: status inversion, rule collision, public/private split, repetition with mutation, and delayed consequence. Only the general mechanism vocabulary is adapted; the upstream multi-concept generation and evaluator loop are intentionally excluded. MIT license.
  - https://github.com/chnjames/stephen-chow-skill/blob/main/references/style-framework.md
  - https://github.com/chnjames/stephen-chow-skill/blob/main/LICENSE
- `sw-dialogue`: dialogue as action, listener response, subtext,
  character-specific language, and beat progression. The upstream skill is
  linked from `shortdrama-story-dialogue/references/sources.md`; no full copy is
  redistributed here.
