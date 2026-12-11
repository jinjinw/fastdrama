"""Application services sharing one runtime context.

``server`` assembles these services and exposes their existing entry points
to the HTTP handler and CLI workflow. Services receive that application
context explicitly; they do not import the server or duplicate its state.
Calls through the context preserve cancellation, callbacks, and job events.

* ``sessions`` manages Agent messages, persistence, cancellation, and continuation.
* ``agent_actions`` executes the tools selected by the Agent.
* ``projects`` lists, reads, and copies projects and their media records.
* ``reports`` assembles trace, usage, image-attempt, and timing views.
* ``jobs`` runs background tasks and maintains locks, progress, and cancellation.
* ``dispatch`` submits planning, production, and rebuild jobs.
* ``planning`` creates and edits plans and prepares production information.
* ``generation`` coordinates stage execution and shared model resources.
* ``assets``, ``storyboards``, and ``clips`` schedule the production DAG.
* ``finalization`` assembles the final video; ``intro`` manages intro versions.
* ``image_attempts`` records, checks, and restores image candidates.
* ``reference_inputs`` binds uploaded references to assets and shots.
* ``voice_casting`` reserves voices and prepares character reference audio.
* ``configuration`` binds run settings; ``media_catalog`` resolves media records.
"""
