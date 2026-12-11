# Sources and adaptation notes

This compact, project-authored skill draws on general craft principles from the
following MIT-licensed Agent Skills. Their upstream files are not redistributed
in this repository; the links are retained for attribution and independent
review.

- `sw-dialogue`: https://github.com/jtydhr88/screenwriting-skills/tree/main/plugins/screenwriting/skills/sw-dialogue
- `sw-scene-craft`: https://github.com/jtydhr88/screenwriting-skills/tree/main/plugins/screenwriting/skills/sw-scene-craft
- `sw-character-conflict`: https://github.com/jtydhr88/screenwriting-skills/tree/main/plugins/screenwriting/skills/sw-character-conflict
- Upstream license: https://github.com/jtydhr88/screenwriting-skills/blob/main/LICENSE

The production skill intentionally omits upstream examples, book summaries, long-form screenplay workflow, and medium-specific formatting. Those materials are useful for study but would add prompt tokens without improving the selected scale's constrained planning contract.

The scale-routing revision also reviewed public short-drama skill designs for missing workflow ideas. In particular, `AnsonYua/writing/short-drama-script` highlighted viewer-first premise stress tests, distinguishing escalation from reversal, and removing polished-but-generic dialogue. No repository license was visible during review, so no wording or files were copied; the local scale modules and contracts were written independently from general dramatic principles.

- Reviewed design: https://github.com/AnsonYua/writing/tree/main/short-drama-script

The scene-game revision adapts general, MIT-licensed principles from two additional Agent Skills. The local wording and schemas are purpose-built for short, shot-bound H3 production rather than copied as a package.

- `comedic-banter-rhythm`: pressure-first exchanges, contrasting speaker functions, escalation, information through friction, and a short payoff beat: https://github.com/JeroTan/novel-writer-english/tree/main/src/skills/writing-techniques/comedic-banter-rhythm
- Upstream license: https://github.com/JeroTan/novel-writer-english/blob/main/LICENSE
- `dna-extraction`: separate a reference work's conflict, humor, density, voice, and subtext mechanisms from its surface expression: https://github.com/jwynia/agent-skills/tree/main/skills/creative/fiction/application/dna-extraction
- Upstream license: https://github.com/jwynia/agent-skills/blob/main/LICENSE
