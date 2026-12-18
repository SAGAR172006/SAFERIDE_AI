---
name: "SafeRide AI — Monochrome Control Room"
description: "Enterprise-grade monochrome security monitoring design system using Black, Charcoal, Graphite, and Smoke White with restrained operational status indicators."
---

## Overview

SafeRide AI is an enterprise-grade, gesture-based security alert and CCTV monitoring application designed for transportation security systems, monitoring centers, and control rooms. The interface prioritizes understated sophistication, operational clarity, and high information density without visual clutter.

The design style is **Enterprise Monochrome Minimalism**: flat, disciplined tonal layering from `#101112` to `#222426`, crisp `1px` borders (`#343638`), typography-led hierarchy in **Inter** and **IBM Plex Mono**, and strict semantic restraint where green, amber, and red appear exclusively for operational states.

### Do's and Don'ts

- **Do** keep black, charcoal, graphite, and smoke white dominant across 95%+ of every screen.
- **Do** use `1px` borders (`#343638`) and subtle tonal shifts (`#191A1C` vs `#222426`) to group information without heavy shadows.
- **Do** use `tabular-nums` on all telemetry metrics, timestamps, FPS readouts, latencies, and table figures.
- **Do** reserve Success (`#35B779`), Warning (`#E5A83B`), and Emergency (`#E05252`) strictly for operational states, alerts, and critical actions.
- **Don't** use blue, purple, cyan, or neon accents anywhere in the interface.
- **Don't** use gradient backgrounds, glassmorphism (`backdrop-blur`), glowing outlines, or decorative illustrations.
- **Don't** use overly rounded pill badges (`rounded-full`) on status cells or table rows; keep radii compact (`4px` to `8px`).

## Colors

The color system is built on a dark monochrome neutral scale anchored by `#101112` (Main Background) and `#F2F2F2` (Smoke White primary text). Operational status colors are used solely to communicate system health, warnings, and emergency alerts.

```yaml
colors:
  background: "#101112"
  on-background: "#F2F2F2"
  sidebar: "#141516"
  on-sidebar: "#F2F2F2"
  surface: "#191A1C"
  on-surface: "#F2F2F2"
  surface-secondary: "#222426"
  on-surface-secondary: "#F2F2F2"
  input: "#202224"
  on-input: "#F2F2F2"
  primary: "#222426"
  on-primary: "#F2F2F2"
  text-primary: "#F2F2F2"
  text-secondary: "#A1A1A1"
  text-muted: "#707478"
  border: "#343638"
  hover: "#2B2D30"
  on-hover: "#F2F2F2"
  selected: "#303337"
  on-selected: "#F2F2F2"
  accent-white: "#F2F2F2"
  success: "#35B779"
  on-success: "#101112"
  warning: "#E5A83B"
  on-warning: "#101112"
  emergency: "#E05252"
  on-emergency: "#101112"
```

## Typography

SafeRide AI uses **Inter** for all UI labels, headings, and controls, paired with **IBM Plex Mono** for incident IDs, timestamps, FPS readouts, latency figures, and dataset/model identifiers. Medium (`500`) and semibold (`600`) weights are applied selectively to establish hierarchy without heavy bolding.

```yaml
typography:
  app-title:
    fontFamily: "Inter"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 26px
    letterSpacing: -0.02em
  page-title:
    fontFamily: "Inter"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.015em
  section-title:
    fontFamily: "Inter"
    fontSize: 15px
    fontWeight: 500
    lineHeight: 22px
    letterSpacing: -0.01em
  telemetry-lg:
    fontFamily: "Inter"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: -0.02em
  telemetry-md:
    fontFamily: "Inter"
    fontSize: 17px
    fontWeight: 500
    lineHeight: 22px
    letterSpacing: -0.01em
  body-md:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
  label-md:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
  caption:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 16px
  micro:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 14px
    letterSpacing: 0.02em
  mono-md:
    fontFamily: "IBM Plex Mono"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 18px
  mono-sm:
    fontFamily: "IBM Plex Mono"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 16px
```

## Layout & Spacing

Desktop-first enterprise application shell featuring a fixed-width `240px` left sidebar (`#141516`), a `52px` top operational bar, and a fluid main workspace (`#101112`) built on a 4px/8px grid. Panels use consistent `16px` (`gutter-md`) or `20px` (`gutter-lg`) internal padding and `16px` grid gaps.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-12: 12px
  gutter-md: 16px
  gutter-lg: 20px
  gutter-xl: 24px
  section: 32px
```

## Elevation & Depth

SafeRide AI uses flat tonal layering and crisp `1px` hairline borders (`#343638`) instead of drop shadows or blur effects. Depth is communicated strictly through surface luminance steps: Main Background (`#101112`) -> Sidebar (`#141516`) -> Primary Panel (`#191A1C`) -> Secondary Surface (`#222426`) -> Hover (`#2B2D30`) -> Selected (`#303337`).

## Shapes

Compact, utilitarian corner radii (`4px` to `8px`) reinforce the precision of control-room software. Inputs, buttons, and status tags use `6px` (`DEFAULT`), while larger panels use `8px` (`lg`). Full pills are avoided for data tables and operational badges.

```yaml
rounded:
  sm: 4px
  DEFAULT: 6px
  lg: 8px
  xl: 10px
```

## Motion & Micro-interaction

Transitions are instantaneous and restrained (`100ms` ease-out) for hover, focus, and toggle states. No decorative looping animations, pulsing dots, or layout-shifting transitions are permitted.

```yaml
motion:
  state-change:
    duration: 100ms
    delay: 0ms
    timingFunction: ease-out
  panel-transition:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
```

## Voice & Content Strategy

Copy is concise, technical, and operator-focused. Labels use sentence case or clean title case for navigation items, with verb-led action labels (`Start Camera`, `Export CSV`, `Acknowledge`, `Mark False Alarm`). Empty states are direct and unadorned (e.g., `"Camera monitoring stopped."`). All numeric telemetry uses consistent units (`FPS`, `ms`, `MB`, `%`) and `YYYY-MM-DD HH:MM:SS` timestamps.

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Input Field** → `@components/input-field.html` — `input-field-text`, `input-field-icon`
- **Table** → `@components/table.html` — `table-standard`, `table-interactive`, `table-selectable`
