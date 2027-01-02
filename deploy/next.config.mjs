// Replaces web/next.config.mjs in the image: the page becomes plain files, which the API serves itself,
// so there is nothing to proxy.
export default {
  agentRules: false,
  experimental: { agentUpgrade: false },
  output: "export",
  env: { NEXT_PUBLIC_CONNECTED: "yes" },
};
