# Make a Series

A series groups independently editable episodes and a shared library of character, prop, and scene references. You can manage it through the Agent or **剧集与共享素材** in the project library.

The project library groups episodes beneath their series, in episode order. Each episode is one project with its own script, storyboards, clips, final video, and production report. Projects that are not part of a series appear under **独立项目**. Expand a series to open an episode, or choose **管理分集与共享素材** to add the next episode and inspect the shared library.

## Start from an existing project

Open a completed project and tell the Agent: “沿用这部的人物、音色和素材，再生成一集完整短剧。” If the project is not in a series yet, the Agent registers it as episode one, saves its available references, and creates the next episode automatically. You do not need to register the series manually. Repeated registration reuses the existing series instead of creating another one.

For manual setup, open **剧集与共享素材**, choose **新建剧集**, and select an existing project as episode one. Search by project title or ID; the source does not need to be the project currently open. The library saves copies of the selected project's reference images and available character reference audio without switching the canvas or regenerating its outputs. Projects without a script cannot be registered yet; projects already in a series continue in their existing series.

You can also create an empty series and begin with its first episode.

## Create the next episode

Open any episode and ask the Agent, for example: “承接上一集，沿用人物和音色，再生成一集完整短剧。” The Agent creates the next episode in the same series, starts planning, and continues to full production. It does not replace the episode you were viewing. You can specify what happens in the new episode, or leave the story to the planner. If you name a different series, the Agent looks it up; if the target is ambiguous, it asks you to clarify.

Alternatively, enter the next episode's brief in the series window and choose **创建并打开本集**, then send the prepared request in the Agent panel. Both entrypoints use the same single-episode workflow, canvas, player, subtitles, and timing report. Asking to finish or revise the current episode does not require creating another episode.

Planning receives the recurring setting, previous episode summary, this episode's brief, and a compact asset catalog—not all earlier scripts. A model matches this episode's characters, props, and scenes to the existing catalog. Unchanged matches reuse the saved files; new entities or different visual states are generated normally. Matching does not rely on keywords in character or scene names.

Character voice reuse uses the saved reference waveform. A deleted temporary speech-service voice ID is not required to reuse that waveform. This only supplies a voice reference to native video generation; it does not dub over or replace H3 dialogue. A different spoken language still requires an appropriate reference.

## Publish changes without changing earlier episodes

Completed full-video generation automatically adds newly generated assets and updates that episode's summary. To save assets earlier, open **共享素材** and choose **保存素材与前情** from the current episode. The summary can be edited there.

The Agent can also publish these assets, update the episode recap, or publish modified shared versions when requested. Ask for a new shared version explicitly; ordinary publication does not replace existing shared assets.

By default, publishing adds new assets without replacing shared ones. Check **将本集修改发布为共享素材新版本** to make modified assets available to subsequently created episodes. Existing episodes keep the versions selected when they were created; publishing does not overwrite their reference images or audio.

Reference assets are shared, but storyboards, shot videos, final videos, and production reports belong to each episode. Creating a new episode does not copy these outputs or their production history. Series data is saved under `outputs/.series/`; each episode stores its pinned references in `artifacts/series_episode.json`.

This initial implementation supports episodic reuse. It does not yet include an automatic season-wide story outline, automatic production of all episodes, or a demonstrated ten-minute single-episode run. Sharing reference files also does not guarantee perfect perceptual identity in every generated shot.
