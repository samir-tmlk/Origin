const api = process.env.ORIGIN_API;
export default {
  agentRules: false,
  experimental: {
    agentUpgrade: false,
    proxyTimeout: 10 * 60 * 1000, // checking an upload or building a montage can outlast 30 s
  },
  env: { NEXT_PUBLIC_CONNECTED: api ? "yes" : "no" },
  async rewrites() {
    return api
      ? [
          {
            source: "/investigations/:path*",
            destination: api + "/investigations/:path*",
          },
          { source: "/demo/:path*", destination: api + "/demo/:path*" },
        ]
      : [];
  },
};
