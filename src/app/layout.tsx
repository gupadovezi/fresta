import type { Metadata } from "next";
import { Newsreader, Outfit } from "next/font/google";
import "./globals.css";

const outfit = Outfit({
  variable: "--font-outfit",
  subsets: ["latin"],
});

const newsreader = Newsreader({
  variable: "--font-newsreader",
  subsets: ["latin"],
  style: ["normal", "italic"],
});

export const metadata: Metadata = {
  title: "Fresta — caderno epistêmico",
  description:
    "Desenhe dados e veja a incerteza epistêmica se separar do ruído. Um processo t de Student, ao vivo, inspirado no EpICL.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="pt-BR" className={`${outfit.variable} ${newsreader.variable} h-full antialiased`}>
      <body className="min-h-full font-sans text-[#1c1915]">{children}</body>
    </html>
  );
}
