"use client";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

type Page = "home" | "upload" | "dashboard" | "team";

interface NavbarProps {
  activePage: Page;
  onNavigate: (page: Page) => void;
}

export default function Navbar({ activePage, onNavigate }: NavbarProps) {
  const { theme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const navItems: { label: string; page: Page }[] = [
    { label: "Home", page: "home" },
    { label: "MRI Upload", page: "upload" },
    { label: "Dashboard", page: "dashboard" },
    { label: "Meet the Team", page: "team" },
  ];

  return (
    <nav className="w-full bg-white dark:bg-[#0a0f1e] border-b border-gray-200 dark:border-[#1e2a3a] px-8 py-4 flex items-center justify-between fixed top-0 left-0 z-50">
      <span
        className="text-xl font-bold text-[#0a0f1e] dark:text-white cursor-pointer tracking-tight"
        onClick={() => onNavigate("home")}
      >
        NeuraSage
      </span>

      <div className="flex items-center gap-8">
        {navItems.map((item) => (
          <button
            key={item.page}
            onClick={() => onNavigate(item.page)}
            className={`text-sm font-medium transition pb-1 ${
              activePage === item.page
                ? "text-[#1a56db] dark:text-[#6b9fff] border-b-2 border-[#1a56db] dark:border-[#6b9fff]"
                : "text-gray-500 dark:text-gray-400 hover:text-[#0a0f1e] dark:hover:text-white"
            }`}
          >
            {item.label}
          </button>
        ))}

        {mounted && (
          <button
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            className="text-xs font-semibold px-4 py-2 border border-gray-300 dark:border-[#1e2a3a] text-gray-600 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-[#1e2a3a] transition"
          >
            {theme === "dark" ? "Light Mode" : "Dark Mode"}
          </button>
        )}
      </div>
    </nav>
  );
}