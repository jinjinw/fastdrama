# Browser dependencies

`markdown-it-15.0.3.min.js` is the unmodified UMD browser bundle from the
[`markdown-it` 15.0.3 npm package](https://www.npmjs.com/package/markdown-it/v/15.0.3),
maintained at <https://github.com/markdown-it/markdown-it>.
It is served locally; the browser does not depend on an external CDN.

The accompanying license files cover markdown-it and its bundled dependencies:
entities, linkify-it, mdurl, punycode.js, and uc.micro.
Application-specific rendering is in `../agent-markdown.js`.

`shortdrama-sans-sc-v1.woff2` is the regular-weight CJK subset of
[Noto Sans SC 2.004](https://github.com/notofonts/noto-cjk/releases/tag/Sans2.004).
The Studio uses it when the browser lacks a system font for Chinese text.
The accompanying `shortdrama-sans-sc.OFL` contains its license.
