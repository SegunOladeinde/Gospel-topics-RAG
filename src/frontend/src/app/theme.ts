// Clerk's sign-in modal, in the app's palette (see globals.css). Clerk works
// out hover and border shades from these, so they're plain hex values.
const shared = {
  fontFamily: "var(--font-source-sans), system-ui, sans-serif",
  fontFamilyButtons: "var(--font-source-sans), system-ui, sans-serif",
  borderRadius: "6px",
  fontSize: "15px",
};

export const clerkVariables = {
  light: {
    ...shared,
    colorPrimary: "#2C4A74",
    colorPrimaryForeground: "#F6F1E6",
    colorBackground: "#F6F1E6",
    colorForeground: "#23211C",
    colorMutedForeground: "#5C5547",
    colorInput: "#EFE8D8",
    colorInputForeground: "#23211C",
    colorBorder: "#CFC3A8",
    colorNeutral: "#23211C",
    colorDanger: "#8C2F25",
    colorModalBackdrop: "rgba(35, 33, 28, 0.4)",
  },
  dark: {
    ...shared,
    colorPrimary: "#93B1DD",
    colorPrimaryForeground: "#1E1B16",
    colorBackground: "#26221B",
    colorForeground: "#E8E0CF",
    colorMutedForeground: "#A89F8B",
    colorInput: "#1E1B16",
    colorInputForeground: "#E8E0CF",
    colorBorder: "#463F33",
    colorNeutral: "#E8E0CF",
    colorDanger: "#E6A397",
    colorModalBackdrop: "rgba(0, 0, 0, 0.55)",
  },
};
