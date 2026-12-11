"""Compatible API providers.

``transport`` handles HTTP requests, streaming, retries, and response text.
``media`` implements image, speech, and video API providers.
``planner`` assembles the planning provider from the following responsibilities:

* ``screenplay``: generate stories and complete scripts, then package shots;
* ``canvas``: compile scripts into editable production plans;
* ``dialogue_direction``: coordinate dialogue direction and review;
* ``dialogue_review``: assess dialogue, story quality, and request fidelity;
* ``cover``: generate and polish cover titles;
* ``production``: enrich approved plans with production details.

``planning_support`` holds shared planning data transformations. Planner mixins
share the provider's configuration, client, and usage tracking. They call other
planning steps through ``self``; the assembled provider defines the entry points.

Import implementations from their owning modules. ``providers.compatible_api``
also exports the existing provider names for consumers of the original API.
"""
