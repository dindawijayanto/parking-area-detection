# ParkirVision — Design System (`DESIGN.md`)

Visual Direction: **Warm Daylight Paper + Espresso Obsidian + Honey Amber** (adapted from the user-provided editorial showcase reference with high-contrast tactile hierarchy).

## 1. Color System (`app/video_parking_ui/style.css`)
| Token | Hex | Role |
|---|---|---|
| `--cream` | `#f7f6f4` | Warm daylight dot-paper page canvas |
| `--white` | `#ffffff` | Stage card, collapsed model accordion rows, split CTA dock |
| `--espresso` | `#1a130c` | Floating pill navbar, telemetry console, active model card, capability ribbon, bottom architectural band |
| `--amber` | `#f5a61c` | Signature warm honey gold fills, circular action buttons, active pills, star dividers |
| `--amber-display` | `#c97700` | High-legibility warm gold display ink for large `<h1>`/`<h2>` keywords |
| `--amber-ink` | `#a15c00` | AA-compliant (`>= 4.5:1`) warm amber ink for small indices & telemetry numerals on light paper |
| `--free` | `#22c55e` | Semantic parking bay vacancy signal inside camera frames & live counter |

## 2. Typography
- **Display (`--font-display`):** `Bricolage Grotesque` (`600`–`800`, `-0.025em` to `-0.03em` tracking)
- **UI & Body (`--font-sans`):** `DM Sans` (`14.5px` base)
- **Tabular Telemetry (`--font-mono`):** `JetBrains Mono` with `font-variant-numeric: tabular-nums`

## 3. Signature Structural Patterns
- **Floating Espresso Pill Navbar (`.pill-nav`):** Rounded `999px` bar floating on cream paper with amber circular emblem, clean centered links, live latency pill, and white pill CTA.
- **Centered Editorial Hero (`.hero-section`):** Centered badge pill, two-tone `Pantau Parkir Motor` display title with 3-sparkle mark, rotating dark circular seal stamp, 3-column showcase (left zero-leakage telemetry, center live framed preview card, right quote + alternating dark/amber chips), and overlapping `[ Video Asli -> | Deteksi Live ]` split dual-pill dock.
- **Full-Width Espresso Capability Ribbon (`.ticker-band`):** Single-row dark band accented with amber `✦` stars and `3px solid #f5a61c` bottom hairline.
- **Dual-Contrast Workspace (`.workspace-grid`):** Crisp white live stage card paired with high-contrast `#1a130c` espresso telemetry console, BEV map, and 10-model selector.
- **Interactive `01.`–`06.` Model Accordion (`.model-accordion-list`):** White rows that expand on click into deep espresso active cards with metric chips & amber action circles, synced with a collapsible full numeric comparison table.
- **Deep Espresso Story Band (`.story-band`):** Bottom architectural band featuring an amber-framed live BEV map, tilted pill badges, and split dark/amber CTA.
