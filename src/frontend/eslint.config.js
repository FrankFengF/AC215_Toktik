// ESLint (`npm run lint`): JavaScript + TypeScript recommended rules and the React hooks rules.
// Not type-aware on purpose: fast, and it works without a full type-check.
import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import reactRefresh from "eslint-plugin-react-refresh";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
  // generated or third-party code: dist/ is the build, components/ui/ is copied from shadcn/ui
  { ignores: ["dist", "src/components/ui"] },
  {
    files: ["**/*.{ts,tsx}"],
    extends: [js.configs.recommended, ...tseslint.configs.recommended, reactHooks.configs.flat.recommended],
    languageOptions: { ecmaVersion: 2022, globals: globals.browser },
    plugins: { "react-refresh": reactRefresh },
    rules: {
      // hot reload only works for files that export components
      "react-refresh/only-export-components": ["warn", { allowConstantExport: true }],
    },
  },
);
