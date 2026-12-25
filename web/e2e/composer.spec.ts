import { expect, test } from "@playwright/test";

test.skip(({ browserName }) => browserName !== "chromium", "composer loading test runs once in Chromium");

const MOCK_DECK = {
  deck: {
    id: "deck-123",
    version: 1,
    status: "brief",
    error: "",
    brief: { prompt: "Seed pitch for a fast CI tool", brand: { colors: [] } },
    storyline: null,
    facts: [],
    slides: [],
    logo: "none",
    logo_note: "",
    logo_colour: "",
    screens: [],
  },
  questions: [],
  pending: [],
};

test("Start button shows loading phases and blocks duplicate submissions", async ({ page }) => {
  let createCalls = 0;
  let releaseCreate = () => {};
  const createGate = new Promise<void>((resolve) => {
    releaseCreate = resolve;
  });

  await page.route("**/api/auth/get-session", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        session: { id: "s1", userId: "u1" },
        user: { id: "u1", email: "test@example.com", name: "Test User" },
      }),
    });
  });

  await page.route("**/api/decks", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }
    if (route.request().method() === "POST") {
      createCalls += 1;
      await createGate;
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify(MOCK_DECK),
      });
      return;
    }
    await route.continue();
  });

  // Delay navigation to /d/deck-123 so we can observe the "Creating your deck..." state.
  await page.route("**/d/deck-123**", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 600));
    await route.fulfill({ status: 200, contentType: "text/html", body: "<html><body>Deck</body></html>" });
  });

  await page.goto("/");
  await page.getByLabel(/What are you/i).fill("Seed pitch for a fast CI tool");

  const startButton = page.getByRole("button", { name: /Start/i });
  await expect(startButton).toBeEnabled();

  // Trigger rapid repeated clicks directly in the DOM before any response arrives.
  await startButton.evaluate((btn) => {
    if (!(btn instanceof HTMLButtonElement)) return;
    btn.click();
    btn.click();
    btn.click();
  });

  await expect(page.getByRole("button", { name: "Starting..." })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Starting..." })).toHaveAttribute("aria-busy", "true");
  await expect(page.locator("button[type='submit'] .animate-spin")).toBeVisible();

  // Wait briefly to confirm no duplicate POST fired.
  await page.waitForTimeout(200);
  expect(createCalls).toBe(1);

  // Release the POST response; the button should transition to "Creating your deck..." while navigating.
  releaseCreate();
  await expect(page.getByRole("button", { name: "Creating your deck..." })).toBeDisabled();
  await expect(page.locator("button[type='submit'] .animate-spin")).toBeVisible();

  await expect(page).toHaveURL(/\/d\/deck-123$/);
  expect(createCalls).toBe(1);
});

test("Start button restores on submission error and shows notice", async ({ page }) => {
  await page.route("**/api/auth/get-session", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        session: { id: "s1", userId: "u1" },
        user: { id: "u1", email: "test@example.com", name: "Test User" },
      }),
    });
  });

  await page.route("**/api/decks", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }
    if (route.request().method() === "POST") {
      await route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ error: "Could not create deck right now." }),
      });
      return;
    }
    await route.continue();
  });

  await page.goto("/");
  await page.getByLabel(/What are you/i).fill("Seed pitch for a fast CI tool");
  await page.getByRole("button", { name: /Start/i }).click();

  await expect(page.getByRole("status")).toHaveText("Could not create deck right now.");
  const startButton = page.getByRole("button", { name: /Start/i });
  await expect(startButton).toBeEnabled();
  await expect(startButton).not.toHaveAttribute("aria-busy", "true");
});
