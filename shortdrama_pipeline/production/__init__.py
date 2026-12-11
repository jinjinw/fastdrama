"""Production stages and their shared contracts.

``pipeline`` assembles ``ShortDramaPipeline`` and advances the production stages.
Its method groups live in ``assets``, ``shots``, ``music``, and ``narration``.

``configuration`` loads settings and constructs the providers. ``references``
binds visual identities, while ``voice_profiles`` formats authored voice identity
and ``dialogue`` prepares reference audio and dialogue QA. ``image_repair`` owns
image retry policies. ``subtitles`` and ``narration_support`` own caption layout
and narration alignment; ``media_utils`` contains shared media/path utilities.

Pipeline entry points and production helper exports remain available from
``pipeline``. Its ``__all__`` lists the public entry points; internal code imports
helpers from the module that owns their implementation.
"""
