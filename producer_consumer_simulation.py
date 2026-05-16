#!/usr/bin/env python3
"""
Producer-Consumer Buffer Simulation with Animation
==================================================
2-buffer system, consumer processing time = 17ms.

Key thresholds:
  - P >= 17ms  : Zero data loss (production rate <= consumption rate)
  - P < 17ms   : Eventual data loss
  - P <= 8.5ms : Continuous loss (both buffers perpetually full)
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from matplotlib.widgets import Slider, Button
import numpy as np
from collections import deque

# ── Simulation engine ──────────────────────────────────────────────────────

C = 17  # consumer processing time (ms)

def simulate(P, duration_ms=300):
    """Run discrete-event simulation and return event log."""
    events = []  # list of (time, type, detail)

    # Buffer: list of [timestamp, None], oldest first
    buffers = [None, None]  # None = empty, int = generation timestamp
    consumer_free_at = 0    # time when consumer becomes idle

    # Align first producer event so we don't start mid-phase
    prod_times = np.arange(0, duration_ms + P, P)
    next_consumer_check = 0

    total_produced = 0
    total_consumed = 0
    total_dropped = 0

    for t_prod in prod_times:
        # Process all consumer activity up to this producer event
        while next_consumer_check <= t_prod:
            if consumer_free_at <= next_consumer_check:
                # Consumer is idle — try to consume
                full_slots = [i for i, v in enumerate(buffers) if v is not None]
                if full_slots:
                    # Take oldest (smallest timestamp)
                    oldest_idx = min(full_slots, key=lambda i: buffers[i])
                    taken_ts = buffers[oldest_idx]
                    buffers[oldest_idx] = None
                    consumer_free_at = next_consumer_check + C
                    total_consumed += 1
                    events.append((next_consumer_check, 'consume', {
                        'slot': oldest_idx, 'ts': taken_ts,
                        'free_at': consumer_free_at
                    }))
            next_consumer_check = min(
                consumer_free_at if consumer_free_at > next_consumer_check else next_consumer_check + 1,
                t_prod
            )
            # If consumer is busy, advance time
            if consumer_free_at > next_consumer_check:
                next_consumer_check = min(consumer_free_at, t_prod)

        # Now handle consumer finishing exactly at t_prod
        if consumer_free_at <= t_prod:
            # Consumer just finished, try to consume before producer generates
            full_slots = [i for i, v in enumerate(buffers) if v is not None]
            if full_slots:
                oldest_idx = min(full_slots, key=lambda i: buffers[i])
                taken_ts = buffers[oldest_idx]
                buffers[oldest_idx] = None
                consumer_free_at = t_prod + C
                total_consumed += 1
                events.append((t_prod, 'consume', {
                    'slot': oldest_idx, 'ts': taken_ts,
                    'free_at': consumer_free_at
                }))

        # Producer generates data
        total_produced += 1
        empty_slots = [i for i, v in enumerate(buffers) if v is None]

        if empty_slots:
            # Fill first empty slot
            idx = empty_slots[0]
            buffers[idx] = t_prod
            events.append((t_prod, 'produce', {
                'slot': idx, 'ts': t_prod, 'dropped': False
            }))
        else:
            # Both full — drop oldest, insert new
            oldest_idx = 0 if buffers[0] < buffers[1] else 1
            dropped_ts = buffers[oldest_idx]
            buffers[oldest_idx] = t_prod
            total_dropped += 1
            events.append((t_prod, 'produce', {
                'slot': oldest_idx, 'ts': t_prod,
                'dropped': True, 'dropped_ts': dropped_ts
            }))

    # After last producer event, let consumer finish remaining
    final_time = prod_times[-1] + C + 10
    t = prod_times[-1]
    while t < final_time:
        if consumer_free_at <= t:
            full_slots = [i for i, v in enumerate(buffers) if v is not None]
            if full_slots:
                oldest_idx = min(full_slots, key=lambda i: buffers[i])
                taken_ts = buffers[oldest_idx]
                buffers[oldest_idx] = None
                consumer_free_at = t + C
                total_consumed += 1
                events.append((t, 'consume', {
                    'slot': oldest_idx, 'ts': taken_ts,
                    'free_at': consumer_free_at
                }))
            else:
                break
        t = consumer_free_at if consumer_free_at > t else t + 1

    return {
        'events': events,
        'total_produced': total_produced,
        'total_consumed': total_consumed,
        'total_dropped': total_dropped,
        'final_buffers': list(buffers),
        'duration': final_time,
    }


# ── Animation ──────────────────────────────────────────────────────────────

def build_state_timeline(events, duration, resolution=1):
    """Convert event log into frame-by-frame state arrays."""
    times = np.arange(0, duration, resolution)
    n = len(times)

    buf0 = np.full(n, np.nan)  # NaN = empty, value = timestamp age
    buf1 = np.full(n, np.nan)
    consumer_busy = np.zeros(n, dtype=bool)
    consumer_remaining = np.zeros(n)
    drop_markers = []  # (time, dropped_timestamp)
    produce_markers = []
    consume_markers = []

    # Replay events into time grid
    b0_ts = None
    b1_ts = None
    cons_free_at = 0
    event_idx = 0

    for i, t in enumerate(times):
        # Process events up to time t
        while event_idx < len(events) and events[event_idx][0] <= t:
            ev_time, ev_type, detail = events[event_idx]
            if ev_type == 'produce':
                produce_markers.append(ev_time)
                if detail['dropped']:
                    drop_markers.append((ev_time, detail['dropped_ts']))
                if detail['slot'] == 0:
                    b0_ts = detail['ts']
                else:
                    b1_ts = detail['ts']
            elif ev_type == 'consume':
                consume_markers.append(ev_time)
                cons_free_at = detail['free_at']
                if detail['slot'] == 0:
                    b0_ts = None
                else:
                    b1_ts = None
            event_idx += 1

        # Record state at time t
        if b0_ts is not None:
            buf0[i] = t - b0_ts  # age
        if b1_ts is not None:
            buf1[i] = t - b1_ts

        consumer_busy[i] = cons_free_at > t
        if consumer_busy[i]:
            consumer_remaining[i] = cons_free_at - t

    return {
        'times': times,
        'buf0': buf0,
        'buf1': buf1,
        'consumer_busy': consumer_busy,
        'consumer_remaining': consumer_remaining,
        'drop_markers': drop_markers,
        'produce_markers': produce_markers,
        'consume_markers': consume_markers,
    }


def create_animation(P=12, duration=250):
    """Create and display the animation for a given producer interval P."""
    sim = simulate(P, duration)
    tl = build_state_timeline(sim['events'], sim['duration'], resolution=1)

    total_produced = sim['total_produced']
    total_consumed = sim['total_consumed']
    total_dropped = sim['total_dropped']

    # Print analysis
    print(f"\n{'='*60}")
    print(f"  Producer Interval P = {P}ms  |  Consumer Time C = {C}ms  |  Buffers = 2")
    print(f"{'='*60}")
    print(f"  Total Produced: {total_produced}")
    print(f"  Total Consumed: {total_consumed}")
    print(f"  Total Dropped:  {total_dropped}")
    print(f"  Drop Rate:      {total_dropped/total_produced*100:.1f}%")
    print(f"  Buffer Capacity Loss Threshold: P >= {C}ms (safe), P <= {C/2}ms (continuous loss)")
    print(f"  Current regime: ", end="")
    if P >= C:
        print("SAFE — no data loss")
    elif P <= C/2:
        print("CONTINUOUS LOSS — buffers perpetually full, constant dropping")
    else:
        print("EVENTUAL LOSS — buffers overflow intermittently")
    print(f"{'='*60}\n")

    # ── Build figure ──
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(
        f'Producer-Consumer Buffer System (P={P}ms, C={C}ms, B=2)',
        fontsize=14, fontweight='bold', y=0.97
    )

    gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.35, wspace=0.3,
                          left=0.06, right=0.98, top=0.92, bottom=0.06)

    # ── Axes ──
    ax_buf = fig.add_subplot(gs[0, :])     # Buffer state
    ax_timeline = fig.add_subplot(gs[1, :])  # Event timeline
    ax_stats = fig.add_subplot(gs[2, 0])     # Stats text
    ax_legend = fig.add_subplot(gs[2, 1])    # Phase diagram / legend

    # ── Buffer visualization ──
    ax_buf.set_xlim(-10, duration + 10)
    ax_buf.set_ylim(-0.5, 5.5)
    ax_buf.set_xlabel('Time (ms)', fontsize=11)
    ax_buf.set_ylabel('Buffer / Consumer', fontsize=11)
    ax_buf.set_yticks([0.5, 1.5, 3.0, 4.5])
    ax_buf.set_yticklabels(['Buffer 0', 'Buffer 1', 'Consumer', 'Drops'])
    ax_buf.grid(True, alpha=0.3, axis='x')
    ax_buf.axhline(y=2.25, color='gray', linewidth=0.5, linestyle='--')

    # Buffer state lines
    buf0_line, = ax_buf.plot([], [], 'o-', color='#2196F3', linewidth=2,
                              markersize=4, label='Buffer 0 (age)')
    buf1_line, = ax_buf.plot([], [], 's-', color='#4CAF50', linewidth=2,
                              markersize=4, label='Buffer 1 (age)')

    # Consumer busy indicator
    cons_fill = ax_buf.fill_between([], 2.5, 3.5, alpha=0.4, color='#FF9800',
                                     label='Consumer Busy')

    # Drop markers
    drop_scatter = ax_buf.scatter([], [], marker='x', color='red', s=80,
                                   zorder=5, label='Data Dropped')

    # Produce / Consume markers on timeline
    prod_scatter = ax_buf.scatter([], [], marker='v', color='#2196F3', s=20,
                                   alpha=0.5, label='Produce')
    cons_scatter = ax_buf.scatter([], [], marker='^', color='#FF9800', s=20,
                                   alpha=0.5, label='Consume')

    ax_buf.legend(loc='upper right', fontsize=8, ncol=3)

    # ── Timeline ──
    ax_timeline.set_xlim(-10, duration + 10)
    ax_timeline.set_ylim(-0.5, 2.5)
    ax_timeline.set_xlabel('Time (ms)', fontsize=11)
    ax_timeline.set_yticks([0, 1, 2])
    ax_timeline.set_yticklabels(['Produce', 'Consume', 'Drop'])
    ax_timeline.grid(True, alpha=0.3, axis='x')

    prod_events_line, = ax_timeline.plot([], [], 'v', color='#2196F3',
                                          markersize=5, label='Produce')
    cons_events_line, = ax_timeline.plot([], [], '^', color='#FF9800',
                                          markersize=5, label='Consume')
    drop_events_line, = ax_timeline.plot([], [], 'x', color='red',
                                          markersize=8, markeredgewidth=2,
                                          label='Drop')

    ax_timeline.legend(loc='upper right', fontsize=8)

    # ── Stats text ──
    ax_stats.axis('off')
    stats_template = (
        f"Producer Interval (P): {P} ms\n"
        f"Consumer Time (C):    {C} ms\n"
        f"Buffer Count (B):     {2}\n"
        f"{'─' * 30}\n"
        f"Produced:  {{prod}}\n"
        f"Consumed:  {{cons}}\n"
        f"Dropped:   {{drop}}\n"
        f"Drop Rate: {{rate:.1f}}%\n"
        f"{'─' * 30}\n"
        f"Safe zone:      P >= {C}ms\n"
        f"Loss zone:      {C/2}ms < P < {C}ms\n"
        f"Continuous:     P <= {C/2}ms"
    )
    stats_text = ax_stats.text(0.02, 0.98, stats_template.format(
        prod=total_produced, cons=total_consumed, drop=total_dropped,
        rate=total_dropped/total_produced*100 if total_produced else 0
    ), transform=ax_stats.transAxes, fontsize=9, fontfamily='monospace',
       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # ── Phase diagram ──
    ax_legend.axis('off')
    ax_legend.set_xlim(0, 30)
    ax_legend.set_ylim(0, 6)

    # Draw a number line showing zones
    for spine in ax_legend.spines.values():
        spine.set_visible(False)

    # Number line
    ax_legend.axhline(y=3, xmin=1/30, xmax=28/30, color='black', linewidth=2)
    ax_legend.set_ylim(0, 6)

    # Markers
    ax_legend.plot(17, 3, 'o', color='green', markersize=12, zorder=5)
    ax_legend.plot(8.5, 3, 'o', color='red', markersize=12, zorder=5)

    ax_legend.text(17, 3.8, f'P={C}ms\nSafe', ha='center', fontsize=9,
                   color='green', fontweight='bold')
    ax_legend.text(8.5, 3.8, f'P={C/2}ms\nContinuous\nLoss', ha='center',
                   fontsize=9, color='red', fontweight='bold')

    # Zones
    ax_legend.axhspan(1.5, 4.5, xmin=17/30, xmax=28/30, alpha=0.15, color='green')
    ax_legend.axhspan(1.5, 4.5, xmin=8.5/30, xmax=17/30, alpha=0.15, color='orange')
    ax_legend.axhspan(1.5, 4.5, xmin=1/30, xmax=8.5/30, alpha=0.15, color='red')

    ax_legend.text(22, 2.0, 'NO LOSS', ha='center', fontsize=8, color='green')
    ax_legend.text(12.75, 2.0, 'EVENTUAL\nLOSS', ha='center', fontsize=8, color='orange')
    ax_legend.text(5, 2.0, 'CONTINUOUS\nLOSS', ha='center', fontsize=8, color='red')

    # Current P marker
    ax_legend.plot(P, 3, 'D', color='purple', markersize=14, zorder=10,
                   markeredgecolor='black', markeredgewidth=1.5)
    ax_legend.text(P, 2.2, f'P={P}', ha='center', fontsize=10, color='purple',
                   fontweight='bold')

    ax_legend.set_title('Phase Diagram', fontsize=10, fontweight='bold')

    # ── Animation update function ──
    def update(frame):
        end_idx = min(frame, len(tl['times']) - 1)
        t_slice = tl['times'][:end_idx + 1]
        current_time = tl['times'][end_idx]

        # Update buffer lines
        b0_valid = ~np.isnan(tl['buf0'][:end_idx + 1])
        b1_valid = ~np.isnan(tl['buf1'][:end_idx + 1])

        if np.any(b0_valid):
            valid_times = t_slice[b0_valid]
            valid_ages = tl['buf0'][:end_idx + 1][b0_valid]
            buf0_line.set_data(valid_times, valid_ages + 0.5)
        else:
            buf0_line.set_data([], [])

        if np.any(b1_valid):
            valid_times = t_slice[b1_valid]
            valid_ages = tl['buf1'][:end_idx + 1][b1_valid]
            buf1_line.set_data(valid_times, valid_ages + 1.5)
        else:
            buf1_line.set_data([], [])

        # Consumer busy fill
        cons_edges = []
        in_busy = False
        busy_start = None
        for i in range(end_idx + 1):
            if tl['consumer_busy'][i] and not in_busy:
                busy_start = tl['times'][i]
                in_busy = True
            elif not tl['consumer_busy'][i] and in_busy:
                cons_edges.append((busy_start, tl['times'][i]))
                in_busy = False
        if in_busy:
            cons_edges.append((busy_start, tl['times'][end_idx]))

        # Rebuild fill_between
        for coll in ax_buf.collections:
            if hasattr(coll, 'set_visible'):
                coll.set_visible(False)
        ax_buf.collections.clear()
        for start, end in cons_edges:
            ax_buf.fill_between([start, end], 2.5, 3.5, alpha=0.4, color='#FF9800')

        # Drop markers
        drop_times = [d[0] for d in tl['drop_markers'] if d[0] <= current_time]
        if drop_times:
            drop_scatter.set_offsets(np.column_stack([drop_times, np.full(len(drop_times), 4.5)]))
        else:
            drop_scatter.set_offsets(np.empty((0, 2)))

        # Produce/consume markers on buffer plot
        p_times = [t for t in tl['produce_markers'] if t <= current_time]
        c_times = [t for t in tl['consume_markers'] if t <= current_time]
        if p_times:
            prod_scatter.set_offsets(np.column_stack([p_times, np.full(len(p_times), -0.3)]))
        if c_times:
            cons_scatter.set_offsets(np.column_stack([c_times, np.full(len(c_times), -0.3)]))

        # Update timeline
        d_times = [d[0] for d in tl['drop_markers'] if d[0] <= current_time]
        p_times_tl = [t for t in p_times if t <= current_time]
        c_times_tl = [t for t in c_times if t <= current_time]

        prod_events_line.set_data(p_times_tl, np.zeros(len(p_times_tl)))
        cons_events_line.set_data(c_times_tl, np.ones(len(c_times_tl)))
        drop_events_line.set_data(d_times, np.full(len(d_times), 2))

        # Update stats
        # Count drops up to current time
        drops_so_far = sum(1 for d in tl['drop_markers'] if d[0] <= current_time)
        prods_so_far = sum(1 for t in tl['produce_markers'] if t <= current_time)
        conss_so_far = sum(1 for t in tl['consume_markers'] if t <= current_time)

        stats_text.set_text(stats_template.format(
            prod=prods_so_far, cons=conss_so_far, drop=drops_so_far,
            rate=drops_so_far/prods_so_far*100 if prods_so_far else 0
        ))

        ax_buf.set_xlim(max(0, current_time - 80), current_time + 30)

        return (buf0_line, buf1_line, drop_scatter, prod_scatter, cons_scatter,
                prod_events_line, cons_events_line, drop_events_line, stats_text)

    frames = len(tl['times'])
    ani = animation.FuncAnimation(fig, update, frames=frames,
                                   interval=30, blit=False, repeat=True)

    plt.show()
    return ani, sim


# ── Multi-scenario comparison ──────────────────────────────────────────────

def compare_scenarios():
    """Side-by-side animation showing 3 scenarios: safe, eventual loss, continuous loss."""
    scenarios = [
        (20, 'Safe (P=20ms ≥ C)'),
        (12, 'Eventual Loss (C/2 < P=12ms < C)'),
        (6,  'Continuous Loss (P=6ms ≤ C/2)'),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(18, 12))
    fig.suptitle('Producer-Consumer System: Three Regimes (C=17ms, B=2)',
                 fontsize=14, fontweight='bold')

    sims = []
    for ax, (P, label) in zip(axes, scenarios):
        sim = simulate(P, 250)
        tl = build_state_timeline(sim['events'], sim['duration'], resolution=1)
        sims.append((P, label, sim, tl))

        ax.set_xlim(0, 250)
        ax.set_ylim(-1, 6)
        ax.set_title(f'{label}  —  Produced: {sim["total_produced"]}  '
                     f'Consumed: {sim["total_consumed"]}  '
                     f'Dropped: {sim["total_dropped"]}  '
                     f'({sim["total_dropped"]/sim["total_produced"]*100:.0f}% loss)',
                     fontsize=10)
        ax.set_xlabel('Time (ms)')
        ax.set_yticks([0, 1, 3, 4.5])
        ax.set_yticklabels(['Buf 0', 'Buf 1', 'Consumer', 'Drops'])
        ax.grid(True, alpha=0.3)

        # Buffer lines
        b0_valid = ~np.isnan(tl['buf0'])
        b1_valid = ~np.isnan(tl['buf1'])
        if np.any(b0_valid):
            ax.plot(tl['times'][b0_valid], tl['buf0'][b0_valid], 'o-',
                    color='#2196F3', markersize=2, linewidth=1, alpha=0.7)
        if np.any(b1_valid):
            ax.plot(tl['times'][b1_valid], tl['buf1'][b1_valid] + 1, 's-',
                    color='#4CAF50', markersize=2, linewidth=1, alpha=0.7)

        # Consumer busy
        cons_edges = []
        in_busy = False
        busy_start = None
        for i in range(len(tl['times'])):
            if tl['consumer_busy'][i] and not in_busy:
                busy_start = tl['times'][i]
                in_busy = True
            elif not tl['consumer_busy'][i] and in_busy:
                cons_edges.append((busy_start, tl['times'][i]))
                in_busy = False
        if in_busy:
            cons_edges.append((busy_start, tl['times'][-1]))
        for start, end in cons_edges:
            ax.fill_between([start, end], 2.5, 3.5, alpha=0.3, color='#FF9800')

        # Drop markers
        for t_drop, _ in tl['drop_markers']:
            ax.axvline(x=t_drop, color='red', alpha=0.4, linewidth=0.8, linestyle='--')
            ax.plot(t_drop, 4.5, 'x', color='red', markersize=8, markeredgewidth=2)

        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='#2196F3', marker='o', label='Buffer 0 age'),
            Line2D([0], [0], color='#4CAF50', marker='s', label='Buffer 1 age'),
            Line2D([0], [0], color='#FF9800', linewidth=8, alpha=0.3, label='Consumer Busy'),
            Line2D([0], [0], color='red', marker='x', linestyle='--', label='Drop'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=7, ncol=2)

    plt.tight_layout()
    plt.show()


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    print("""
╔══════════════════════════════════════════════════════════════╗
║  Producer-Consumer Buffer Simulation                       ║
║  Consumer: 17ms processing, 2 buffers                      ║
║                                                            ║
║  Thresholds:                                               ║
║    P >= 17ms   → SAFE (zero data loss)                     ║
║    8.5 < P < 17ms → EVENTUAL LOSS (backlog accumulation)  ║
║    P <= 8.5ms  → CONTINUOUS LOSS (buffers always full)    ║
╚══════════════════════════════════════════════════════════════╝
""")

    if len(sys.argv) > 1 and sys.argv[1] == 'compare':
        print("Showing 3-scenario comparison...")
        compare_scenarios()
    else:
        # Default: interactive single-scenario animation
        P = float(sys.argv[1]) if len(sys.argv) > 1 else 12
        print(f"Showing animation for P={P}ms...")
        print("Usage: python producer_consumer_simulation.py [P_ms]")
        print("       python producer_consumer_simulation.py compare  (3 scenarios)\n")
        create_animation(P, duration=250)
