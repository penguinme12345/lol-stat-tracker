import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { RouterProvider, createBrowserRouter } from "react-router";
import { AppLayout } from "./components/Layout";
import "@fontsource-variable/schibsted-grotesk";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./index.css";
import { ApiError } from "./lib/api";
import { Champions } from "./pages/Champions";
import { Coaching } from "./pages/Coaching";
import { Home } from "./pages/Home";
import { Legal, NotFound } from "./pages/Legal";
import { Matches } from "./pages/Matches";
import { Matchups } from "./pages/Matchups";
import { Overview } from "./pages/Overview";
import { PlayerLayout } from "./pages/PlayerLayout";
import { Stats } from "./pages/Stats";
import { Trophies } from "./pages/Trophies";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 60_000,
      refetchOnWindowFocus: false,
      // Don't retry client errors like 404; do retry flaky network/server errors once.
      retry: (count, err) => !(err instanceof ApiError && err.status < 500) && count < 1,
    },
  },
});

export const router = createBrowserRouter([
  {
    element: <AppLayout />,
    children: [
      { path: "/", element: <Home /> },
      { path: "/legal", element: <Legal /> },
      {
        path: "/p/:server/:slug",
        element: <PlayerLayout />,
        children: [
          { index: true, element: <Overview /> },
          { path: "matches", element: <Matches /> },
          // Chart pages load on demand so the charting library isn't in the first download.
          { path: "matches/:matchId", lazy: async () => ({ Component: (await import("./pages/MatchDetail")).MatchDetail }) },
          { path: "throws", lazy: async () => ({ Component: (await import("./pages/Throws")).Throws }) },
          { path: "trends", lazy: async () => ({ Component: (await import("./pages/Trends")).Trends }) },
          { path: "lp", lazy: async () => ({ Component: (await import("./pages/LpGains")).LpGains }) },
          { path: "champions", element: <Champions /> },
          { path: "matchups", element: <Matchups /> },
          { path: "coaching", element: <Coaching /> },
          { path: "trophies", element: <Trophies /> },
          { path: "stats", element: <Stats /> },
        ],
      },
      { path: "*", element: <NotFound /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
