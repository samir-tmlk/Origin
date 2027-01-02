const api = process.env.ORIGIN_API;
export default {
  agentRules: false,
  experimental: { agentUpgrade: false },
  env: { NEXT_PUBLIC_CONNECTED: api ? "yes" : "no" },
  async rewrites() {
    return api
      ? [
          {
            source: "/investigations/:path*",
            destination: api + "/investigations/:path*",
          },
        ]
      : [];
  },
};
