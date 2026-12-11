/* Render assistant prose only. User input and stored messages remain unchanged. */
(() => {
  let renderer = null;
  function createRenderer() {
    const markdown = window.markdownit({html: false, breaks: true, linkify: true, typographer: false});
    const validateLink = markdown.validateLink.bind(markdown);
    markdown.validateLink = (href) => {
      if (!validateLink(href)) return false;
      try {
        return ["http:", "https:", "mailto:"].includes(new URL(href, document.baseURI).protocol);
      } catch {
        return false;
      }
    };
    const openLink = markdown.renderer.rules.link_open || ((tokens, index, options, env, self) =>
      self.renderToken(tokens, index, options));
    markdown.renderer.rules.link_open = (tokens, index, options, env, self) => {
      tokens[index].attrSet("target", "_blank");
      tokens[index].attrSet("rel", "noopener noreferrer");
      return openLink(tokens, index, options, env, self);
    };
    // Reference images have their own approval cards. Markdown must not load remote images.
    markdown.renderer.rules.image = (tokens, index) => markdown.utils.escapeHtml(tokens[index].content || "图片");
    return markdown;
  }
  window.renderAgentMarkdown = (content) => {
    const text = String(content ?? "");
    if (!window.markdownit) return escapeHtml(text).replace(/\n/g, "<br>");
    renderer ||= createRenderer();
    return renderer.render(text);
  };
})();
