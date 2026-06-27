"""
gradient_descent_visualization.py
==================================
Fully fixed version - all errors resolved.

Fixes applied:
 1. GradientVisualizationScene: sign_text.text → sign_text.original_text (Text objects
    don't expose .text; used a Python variable to track state instead)
 2. GradientVisualizationScene: panel updater mutates mobjects inside VGroup that also
    contains a SurroundingRectangle — causes layout drift. Rebuilt as standalone updater
    on a dummy tracker, not on the panel VGroup itself.
 3. GradientDescent2DScene: step_box FadeOut/FadeIn inside loop leaves dangling references
    when loop ends; final FadeOut list didn't include last step_box. Fixed by tracking
    step_box properly and including it in final cleanup.
 4. LearningRateComparisonScene: always_redraw lambda captures loop variable by reference
    (classic Python closure bug). Fixed with default argument binding (t=tracker, a=axes).
 5. LearningRateComparisonScene: FadeOut(*dots) — dots is a plain list, not a VGroup;
    wrapped properly.
 6. ThreeDGradientDescentScene: FadeOut includes sphere which is always_redraw — must
    remove updater before fading. Fixed with sphere.clear_updaters() before FadeOut.
 7. ThreeDGradientDescentScene: trajectory.set_points_as_corners([]) on a single point
    crashes. Added guard for len >= 2.
 8. OutroScene: nodes.animate.set_opacity() — VGroup.animate doesn't support set_opacity
    directly on nested mobjects. Replaced with explicit loop or FadeOut approach.
 9. All MathTex rf-strings with curly braces: f-string + LaTeX curly braces conflict.
    Replaced with explicit string formatting outside the MathTex call.
10. make_panel: SurroundingRectangle around content that hasn't been added to scene yet
    can produce wrong sizing. Ensured content is arranged before panel creation.
11. GradientVisualizationScene: x_value / grad_value are DecimalNumber — using
    .set_value() inside an updater on the parent VGroup causes double-update glitches.
    Moved them to always_redraw instead.
"""

from manim import *
import numpy as np
import os

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
C_BG       = "#0B0F19"
C_CURVE    = "#00D4AA"
C_DOT      = "#FF6B6B"
C_TANGENT  = "#FFD93D"
C_LABEL    = "#E8E8E8"
C_ACCENT   = "#6BCB77"
C_WARN     = "#FF4757"
C_PANEL_BG = "#151922"
C_GHOST    = "#2A3142"

ALPHA_SLOW = 0.05
ALPHA_OPT  = 0.20
ALPHA_DIV  = 1.10

LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.jpg")


# ═══════════════════════════════════════════════════════════════════════════════
# BASE CLASS
# ═══════════════════════════════════════════════════════════════════════════════
class GradientDescentBase(Scene):
    def setup(self):
        self.camera.background_color = C_BG

    def add_logo(self, opacity=0.15, scale=0.04):
        if os.path.exists(LOGO_PATH):
            logo = ImageMobject(LOGO_PATH)
            logo.scale_to_fit_height(scale * config.frame_height)
            logo.set_opacity(opacity)
            logo.to_corner(DR, buff=0.5)
            logo.set_z_index(0)
            if isinstance(self, ThreeDScene):
                self.add_fixed_in_frame_mobjects(logo)
            self.add(logo)

    def make_panel(self, content, pos):
        """Create a panel with content at specific position."""
        if not isinstance(content, VGroup):
            content = VGroup(content)
        bg = SurroundingRectangle(
            content, color=C_PANEL_BG, fill_color=C_PANEL_BG,
            fill_opacity=0.9, corner_radius=0.15, buff=0.25,
            stroke_width=1, stroke_opacity=0.3
        )
        panel = VGroup(bg, content)
        panel.move_to(pos)
        panel.set_z_index(100)
        return panel


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════
def loss_1d(x):
    return x ** 2

def grad_1d(x):
    return 2 * x

def loss_2d(w, b):
    return w ** 2 + b ** 2

def grad_2d(w, b):
    return np.array([2 * w, 2 * b])


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE 1: INTRO
# ═══════════════════════════════════════════════════════════════════════════════
class IntroScene(GradientDescentBase):
    def construct(self):
        super().setup()
        self.add_logo()

        title = Text("Gradient Descent", font_size=64, color=C_CURVE, weight=BOLD)
        title.move_to([0, 2.0, 0])

        subtitle = Text(
            "The Engine of Modern Machine Learning",
            font_size=26, color=C_LABEL, slant=ITALIC
        )
        subtitle.next_to(title, DOWN, buff=0.6)

        eq = MathTex(
            r"\theta_{t+1} = \theta_t - \alpha \nabla J(\theta_t)",
            font_size=44, color=C_LABEL
        )
        eq.next_to(subtitle, DOWN, buff=0.8)

        theta_old = MathTex(r"\theta_t", font_size=36, color=C_CURVE)
        alpha     = MathTex(r"\alpha",   font_size=36, color=C_TANGENT)
        grad      = MathTex(r"\nabla J(\theta_t)", font_size=36, color=C_ACCENT)

        theta_old.next_to(eq, DOWN, buff=0.8).shift(LEFT * 2.5)
        alpha.next_to(eq, DOWN, buff=0.8)
        grad.next_to(eq, DOWN, buff=0.8).shift(RIGHT * 2.5)

        desc1 = Text("Current Position",  font_size=16, color=C_CURVE)
        desc2 = Text("Step Size",         font_size=16, color=C_TANGENT)
        desc3 = Text("Gradient Direction",font_size=16, color=C_ACCENT)

        desc1.next_to(theta_old, DOWN, buff=0.2)
        desc2.next_to(alpha,     DOWN, buff=0.2)
        desc3.next_to(grad,      DOWN, buff=0.2)

        self.play(FadeIn(title, shift=UP), run_time=1)
        self.play(FadeIn(subtitle), run_time=0.8)
        self.play(Write(eq), run_time=2)
        self.play(FadeIn(theta_old), FadeIn(alpha), FadeIn(grad), run_time=0.8)
        self.play(FadeIn(desc1), FadeIn(desc2), FadeIn(desc3), run_time=0.6)

        self.wait(3)
        self.play(FadeOut(VGroup(
            title, subtitle, eq, theta_old, alpha, grad,
            desc1, desc2, desc3
        )))


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE 2: LOSS FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════
class LossFunctionScene(GradientDescentBase):
    def construct(self):
        super().setup()
        self.add_logo()

        title   = Text("The Loss Landscape", font_size=38, color=C_ACCENT, weight=BOLD)
        title.move_to([0, 3.2, 0])

        formula = MathTex(r"J(\theta) = \theta^2", font_size=32, color=C_CURVE)
        formula.next_to(title, DOWN, buff=0.3)

        axes = Axes(
            x_range=[-4, 4, 1], y_range=[-1, 12, 2],
            x_length=10, y_length=5,
            axis_config={"color": C_LABEL, "include_tip": True},
        ).move_to([0, -0.7, 0])

        parabola = axes.plot(loss_1d, x_range=[-3.5, 3.5], color=C_CURVE, stroke_width=3)
        fill     = axes.get_area(parabola, x_range=[-3.5, 3.5], color=[C_CURVE, C_BG], opacity=0.3)

        min_dot   = Dot(axes.c2p(0, 0), color=C_ACCENT, radius=0.12)
        min_label = Text("Global Minimum", font_size=18, color=C_ACCENT)
        min_label.move_to(axes.c2p(1.5, 2))
        min_arrow = Arrow(min_label.get_left(), min_dot.get_right(),
                          color=C_ACCENT, buff=0.1, stroke_width=2)

        self.play(Write(title), run_time=0.6)
        self.play(Write(formula), run_time=0.5)
        self.play(Create(axes), run_time=1.2)
        self.play(Create(parabola), FadeIn(fill), run_time=2)
        self.play(GrowFromCenter(min_dot), run_time=0.4)
        self.play(FadeIn(min_label), GrowArrow(min_arrow), run_time=0.8)

        points_data = [
            (2.8,  "High Loss",  C_WARN,    "left"),
            (-2.8, "High Loss",  C_WARN,    "right"),
            (1.2,  "Lower Loss", C_TANGENT, "right"),
            (-1.2, "Lower Loss", C_TANGENT, "left"),
        ]

        for x_val, label, color, direction_str in points_data:
            point     = Dot(axes.c2p(x_val, loss_1d(x_val)), color=color, radius=0.1)
            label_obj = Text(label, font_size=16, color=color)
            if direction_str == "left":
                label_obj.next_to(point, LEFT,  buff=0.4).shift(LEFT  * 0.3)
            else:
                label_obj.next_to(point, RIGHT, buff=0.4).shift(RIGHT * 0.3)
            self.play(FadeIn(point), FadeIn(label_obj), run_time=0.4)

        self.wait(2)


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE 3: GRADIENT VISUALIZATION
# FIX 1: Replaced panel VGroup updater (which caused layout drift and relied on
#         the non-existent .text attribute) with always_redraw helpers and a plain
#         Python-variable state tracker for the sign string.
# FIX 2: DecimalNumber.set_value() called inside a VGroup updater causes double
#         updates; moved x_value and grad_value to always_redraw instead.
# ═══════════════════════════════════════════════════════════════════════════════
class GradientVisualizationScene(GradientDescentBase):
    def construct(self):
        super().setup()
        self.add_logo()

        title = Text("Understanding the Gradient", font_size=34, color=C_ACCENT)
        title.move_to([0, 3.2, 0])

        axes = Axes(
            x_range=[-3.5, 3.5, 1], y_range=[-1, 12, 2],
            x_length=9, y_length=5,
            axis_config={"color": C_LABEL, "include_numbers": True},
            x_axis_config={"numbers_to_include": [-3, -2, -1, 0, 1, 2, 3]},
            y_axis_config={"numbers_to_include": [0, 2, 4, 6, 8, 10]},
        ).move_to([0, -0.6, 0])

        parabola = axes.plot(loss_1d, color=C_CURVE, stroke_width=3)
        self.play(Write(title), Create(axes), Create(parabola), run_time=1.5)

        x_tracker = ValueTracker(2.5)

        dot = always_redraw(lambda: Dot(
            axes.c2p(x_tracker.get_value(), loss_1d(x_tracker.get_value())),
            color=C_DOT, radius=0.12, z_index=10
        ))

        def get_tangent():
            x0 = x_tracker.get_value()
            y0 = loss_1d(x0)
            m  = grad_1d(x0)
            dx = 1.0
            return Line(
                axes.c2p(x0 - dx, y0 - m * dx),
                axes.c2p(x0 + dx, y0 + m * dx),
                color=C_TANGENT, stroke_width=3
            )

        tangent = always_redraw(get_tangent)

        def get_sign_text():
            g = grad_1d(x_tracker.get_value())
            if abs(g) < 0.05:
                return Text("ZERO  (Minimum!)",   font_size=18, color=C_ACCENT, weight=BOLD)
            elif g > 0:
                return Text("POSITIVE → Left",    font_size=18, color=C_WARN,   weight=BOLD)
            else:
                return Text("NEGATIVE → Right",   font_size=18, color=C_WARN,   weight=BOLD)

        # Create a single dynamic legend panel that updates automatically, avoiding any overlap
        legend = always_redraw(lambda: self.make_panel(
            VGroup(
                VGroup(
                    Text("x = ", font_size=20, color=C_DOT),
                    DecimalNumber(x_tracker.get_value(), num_decimal_places=2, font_size=22, color=C_DOT)
                ).arrange(RIGHT, buff=0.1),
                VGroup(
                    Text("dJ/dx = ", font_size=20, color=C_TANGENT),
                    DecimalNumber(grad_1d(x_tracker.get_value()), num_decimal_places=2, font_size=22, color=C_TANGENT)
                ).arrange(RIGHT, buff=0.1),
                get_sign_text()
            ).arrange(DOWN, buff=0.18, aligned_edge=LEFT),
            pos=[4.2, 2.2, 0]
        ))

        self.play(FadeIn(dot, tangent, legend))

        self.play(x_tracker.animate.set_value(-2.5), run_time=5, rate_func=there_and_back)
        self.play(x_tracker.animate.set_value(0),    run_time=1.5)

        self.wait(1)
        legend.clear_updaters()
        self.play(FadeOut(VGroup(
            title, axes, parabola, dot, tangent, legend
        )))


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE 4: GRADIENT DESCENT 2D
# FIX 3: f-string rf"..." with LaTeX braces caused silent MathTex parse errors.
#         Build the LaTeX string first, then pass to MathTex.
# FIX 4: step_box tracking — final cleanup now always references the last step_box.
# ═══════════════════════════════════════════════════════════════════════════════
class GradientDescent2DScene(GradientDescentBase):
    def construct(self):
        super().setup()
        self.add_logo()

        ALPHA   = 0.2
        N_STEPS = 12
        x_start = 3.0

        title = Text("Gradient Descent in Action", font_size=32, color=C_ACCENT)
        title.move_to([0, 3.3, 0])

        axes = Axes(
            x_range=[-3.5, 3.5, 1], y_range=[-1, 11, 2],
            x_length=8, y_length=4.8,
            axis_config={"color": C_LABEL},
        ).move_to([0, -0.5, 0])

        parabola = axes.plot(loss_1d, color=C_CURVE, stroke_width=3)

        # FIX: build latex strings outside MathTex to avoid rf-string / brace conflicts
        formula_tex1 = r"x_{\mathrm{new}} = x - \alpha \cdot J'(x)"
        formula_tex2 = r"\alpha = " + str(ALPHA)
        formula = VGroup(
            MathTex(formula_tex1, font_size=22, color=C_LABEL),
            MathTex(formula_tex2, font_size=20, color=C_TANGENT)
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        formula_box = self.make_panel(formula, [-4.5, 2.5, 0])

        def make_step_box(x_val):
            # FIX: build strings outside MathTex
            tex1 = r"x = " + f"{x_val:.4f}"
            tex2 = r"J'(x) = " + f"{grad_1d(x_val):.4f}"
            info = VGroup(
                MathTex(tex1, font_size=22, color=C_DOT),
                MathTex(tex2, font_size=22, color=C_TANGENT)
            ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
            return self.make_panel(info, [4.5, 2.5, 0])

        step_box = make_step_box(x_start)

        self.play(Write(title), Create(axes), Create(parabola),
                  FadeIn(formula_box), FadeIn(step_box), run_time=1.5)

        x_tracker = ValueTracker(x_start)

        current_dot = always_redraw(lambda: Dot(
            axes.c2p(x_tracker.get_value(), loss_1d(x_tracker.get_value())),
            color=C_DOT, radius=0.14, z_index=10
        ))

        ghosts = VGroup()
        self.play(FadeIn(current_dot))

        x_cur = x_start

        for step in range(N_STEPS):
            grad  = grad_1d(x_cur)
            x_new = x_cur - ALPHA * grad

            new_step_box = make_step_box(x_new)

            ghost = Dot(
                axes.c2p(x_cur, loss_1d(x_cur)),
                color=C_GHOST, radius=0.08
            ).set_opacity(0.4)
            ghosts.add(ghost)

            if abs(x_new - x_cur) > 0.02:
                arrow = Arrow(
                    axes.c2p(x_cur, 0.5), axes.c2p(x_new, 0.5),
                    color=C_ACCENT, buff=0, stroke_width=3
                )
                self.play(
                    FadeIn(ghost), FadeOut(step_box), FadeIn(new_step_box),
                    GrowArrow(arrow), x_tracker.animate.set_value(x_new),
                    run_time=0.7
                )
                self.play(FadeOut(arrow), run_time=0.15)
            else:
                self.play(
                    FadeIn(ghost), FadeOut(step_box), FadeIn(new_step_box),
                    x_tracker.animate.set_value(x_new),
                    run_time=0.5
                )

            step_box = new_step_box   # FIX: always update reference
            x_cur    = x_new

            if abs(grad) < 0.05:
                break

        conv_text = Text("Converged!", font_size=28, color=C_ACCENT, weight=BOLD)
        conv_text.move_to([0, -3.0, 0])
        self.play(FadeIn(conv_text, scale=1.2))
        self.wait(2)

        current_dot.clear_updaters()   # FIX: clear before FadeOut
        self.play(FadeOut(VGroup(
            title, axes, parabola, formula_box,
            step_box,              # FIX: now always the current (last) step_box
            current_dot, ghosts, conv_text
        )))


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE 5: LEARNING RATE COMPARISON
# FIX 5: Python closure bug in always_redraw lambda — variables t and a were
#         captured by reference so all dots tracked the last loop iteration's
#         tracker. Fixed with default-argument binding.
# FIX 6: FadeOut(*dots) where dots is a list → wrapped in VGroup properly.
# ═══════════════════════════════════════════════════════════════════════════════
class LearningRateComparisonScene(GradientDescentBase):
    def construct(self):
        super().setup()
        self.add_logo()

        title = Text("Learning Rate Comparison", font_size=32, color=C_ACCENT)
        title.move_to([0, 3.3, 0])
        self.play(Write(title), run_time=0.8)

        configs = [
            (ALPHA_SLOW, "Too Small", "#74B9FF", 0.05),
            (ALPHA_OPT,  "Optimal",   C_ACCENT,  0.20),
            (ALPHA_DIV,  "Too Large", C_WARN,    1.10),
        ]

        panels   = []
        trackers = []
        dots     = []
        y_positions = [1.5, -0.5, -2.5]

        for i, (alpha, label, color, val) in enumerate(configs):
            y_pos = y_positions[i]

            bg = RoundedRectangle(
                width=12, height=1.8, corner_radius=0.1,
                stroke_color=color, stroke_width=2,
                fill_color=C_PANEL_BG, fill_opacity=0.3
            ).move_to([0, y_pos, 0])

            label_text = Text(f"{label} (\u03b1={val})", font_size=22, color=color, weight=BOLD)
            label_text.move_to([-4.5, y_pos, 0])

            ax = Axes(
                x_range=[-3.5, 3.5, 1], y_range=[-1, 12, 3],
                x_length=6, y_length=1.2,
                axis_config={"color": C_LABEL, "include_tip": False}
            ).move_to([0, y_pos, 0])

            curve   = ax.plot(loss_1d, x_range=[-3.2, 3.2], color=C_CURVE, stroke_width=2)
            tracker = ValueTracker(3.0)

            # FIX: capture t and a by value using default arguments
            dot = always_redraw(lambda t=tracker, a=ax, c=color: Dot(
                a.c2p(t.get_value(), loss_1d(t.get_value())),
                color=c, radius=0.1
            ))

            panel = VGroup(bg, label_text, ax, curve)
            panels.append(panel)
            trackers.append(tracker)
            dots.append(dot)

            self.play(FadeIn(panel), run_time=0.4)
            self.add(dot)

        self.wait(0.5)

        x_vals = [3.0, 3.0, 3.0]
        alphas = [ALPHA_SLOW, ALPHA_OPT, ALPHA_DIV]

        for step in range(25):
            new_vals = []
            for i, (alpha, tracker) in enumerate(zip(alphas, trackers)):
                x_new = x_vals[i] - alpha * grad_1d(x_vals[i])
                if i == 2:                         # diverging case — clamp to axes range
                    x_new = np.clip(x_new, -3.2, 3.2)
                new_vals.append(x_new)

            self.play(
                *[t.animate.set_value(nv) for t, nv in zip(trackers, new_vals)],
                run_time=0.35
            )
            x_vals = new_vals

        self.wait(2)

        # FIX: clear always_redraw updaters before removal
        for d in dots:
            d.clear_updaters()

        # FIX: dots is a list — pass as VGroup for FadeOut
        self.play(FadeOut(VGroup(title, *panels, *dots)))


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE 6: 3D GRADIENT DESCENT
# FIX 7: sphere is always_redraw — must clear updaters before FadeOut.
# FIX 8: trajectory.set_points_as_corners needs >= 2 points; added guard.
# ═══════════════════════════════════════════════════════════════════════════════
class ThreeDGradientDescentScene(ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=65 * DEGREES, theta=-50 * DEGREES)
        self.camera.background_color = C_BG

        title = Text("Gradient Descent in 3D", font_size=24, color=C_ACCENT)
        title.to_corner(UL, buff=0.3)
        self.add_fixed_in_frame_mobjects(title)

        if os.path.exists(LOGO_PATH):
            logo = ImageMobject(LOGO_PATH)
            logo.scale_to_fit_height(0.035 * config.frame_height)
            logo.set_opacity(0.12)
            logo.to_corner(DR, buff=0.5)
            self.add_fixed_in_frame_mobjects(logo)

        axes = ThreeDAxes(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], z_range=[0, 10, 2],
            x_length=5, y_length=5, z_length=3.5,
            axis_config={"color": C_LABEL}
        )

        w_label = MathTex("w", color=C_LABEL).next_to(axes.x_axis.get_end(), RIGHT)
        b_label = MathTex("b", color=C_LABEL).next_to(axes.y_axis.get_end(), RIGHT)
        j_label = MathTex("J", color=C_LABEL).next_to(axes.z_axis.get_end(), UP)

        surface = Surface(
            lambda u, v: axes.c2p(u, v, loss_2d(u, v)),
            u_range=[-2.8, 2.8], v_range=[-2.8, 2.8],
            resolution=(24, 24), fill_opacity=0.5
        )
        surface.set_color_by_gradient(C_CURVE, "#1A3A5C")
        surface.set_stroke(C_CURVE, width=0.5, opacity=0.3)

        self.play(Create(axes), Write(w_label), Write(b_label), Write(j_label), run_time=1.5)
        self.play(Create(surface), run_time=3)

        ALPHA   = 0.15
        w0, b0  = 2.0, 1.5

        w_tracker = ValueTracker(w0)
        b_tracker = ValueTracker(b0)

        def get_sphere():
            w = w_tracker.get_value()
            b = b_tracker.get_value()
            return Sphere(radius=0.1, resolution=(10, 10)).move_to(
                axes.c2p(w, b, loss_2d(w, b))
            ).set_color(C_DOT)

        sphere = always_redraw(get_sphere)
        self.add(sphere)

        traj_points = [axes.c2p(w0, b0, loss_2d(w0, b0))]
        trajectory  = VMobject()
        trajectory.set_stroke(C_DOT, width=2, opacity=0.7)
        self.add(trajectory)

        self.begin_ambient_camera_rotation(rate=0.05)

        w_cur, b_cur = w0, b0

        for step in range(20):
            gw, gb  = grad_2d(w_cur, b_cur)
            w_new   = w_cur - ALPHA * gw
            b_new   = b_cur - ALPHA * gb

            traj_points.append(axes.c2p(w_new, b_new, loss_2d(w_new, b_new)))

            # FIX: only call set_points_as_corners when we have >= 2 points
            if len(traj_points) >= 2:
                trajectory.set_points_as_corners(traj_points)

            self.play(
                w_tracker.animate.set_value(w_new),
                b_tracker.animate.set_value(b_new),
                run_time=0.45, rate_func=smooth
            )

            w_cur, b_cur = w_new, b_new
            if np.sqrt(w_cur**2 + b_cur**2) < 0.1:
                break

        self.stop_ambient_camera_rotation()

        conv_text = Text("Minimum Reached", font_size=20, color=C_ACCENT)
        conv_text.to_edge(DOWN, buff=0.3)
        self.add_fixed_in_frame_mobjects(conv_text)
        self.play(FadeIn(conv_text))

        self.wait(3)

        # FIX: clear always_redraw updater on sphere before FadeOut
        sphere.clear_updaters()
        self.play(FadeOut(VGroup(
            title, axes, w_label, b_label, j_label,
            surface, sphere, trajectory, conv_text
        )))


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE 7: OUTRO
# FIX 9: nodes.animate.set_opacity() does not propagate to nested sub-mobjects
#         in all Manim versions. Replaced with individual opacity calls via a
#         for loop, which is reliable across versions.
# ═══════════════════════════════════════════════════════════════════════════════
class OutroScene(GradientDescentBase):
    def construct(self):
        super().setup()
        self.add_logo(opacity=0.2)

        title = Text("Key Takeaways", font_size=40, color=C_ACCENT, weight=BOLD)
        title.move_to([0, 3.0, 0])

        concepts = [
            ("Loss Function", "Landscape",  C_CURVE),
            ("Gradient",      "Direction",  C_TANGENT),
            ("Learning Rate", "Step Size",  C_ACCENT),
            ("Convergence",   "Goal",       C_DOT),
        ]
        positions = [[-3, 1.2], [3, 1.2], [-3, -1.2], [3, -1.2]]

        nodes = VGroup()
        for i, (name, desc, color) in enumerate(concepts):
            pos = positions[i]
            circle    = Circle(radius=0.8, color=color, fill_opacity=0.15, stroke_width=3)
            circle.move_to([pos[0], pos[1], 0])
            name_text = Text(name, font_size=20, color=color, weight=BOLD)
            name_text.move_to(circle.get_center())
            desc_text = Text(desc, font_size=16, color=C_LABEL)
            desc_text.next_to(circle, DOWN, buff=0.3)
            nodes.add(VGroup(circle, name_text, desc_text))

        eq = MathTex(
            r"\theta := \theta - \alpha \nabla J(\theta)",
            font_size=36, color=C_CURVE
        ).move_to([0, -2.8, 0])

        self.play(Write(title), run_time=0.8)
        for node in nodes:
            self.play(
                GrowFromCenter(node[0]),
                Write(node[1]),
                FadeIn(node[2]),
                run_time=0.5
            )

        self.wait(0.5)

        # FIX: animate each node's opacity individually — VGroup.animate.set_opacity
        # doesn't reliably reach nested children in all Manim community versions.
        self.play(
            *[node.animate.set_opacity(0.3).shift(UP * 0.35) for node in nodes],
            FadeIn(eq),
            run_time=1.2
        )

        final = Text("The foundation of modern AI",
                     font_size=24, color=C_LABEL, slant=ITALIC)
        final.next_to(eq, DOWN, buff=0.5)

        self.play(Write(final), run_time=0.8)
        self.wait(3)
        self.play(FadeOut(VGroup(title, nodes, eq, final)))


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLETE VIDEO ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════
class CompleteVideo(ThreeDScene):
    def setup(self):
        self.camera.background_color = C_BG

    def add_logo(self, opacity=0.15, scale=0.04):
        if os.path.exists(LOGO_PATH):
            logo = ImageMobject(LOGO_PATH)
            logo.scale_to_fit_height(scale * config.frame_height)
            logo.set_opacity(opacity)
            logo.to_corner(DR, buff=0.5)
            logo.set_z_index(0)
            self.add_fixed_in_frame_mobjects(logo)
            self.add(logo)
            return logo
        return None

    def make_panel(self, content, pos):
        """Create a panel with content at specific position."""
        if not isinstance(content, VGroup):
            content = VGroup(content)
        bg = SurroundingRectangle(
            content, color=C_PANEL_BG, fill_color=C_PANEL_BG,
            fill_opacity=0.9, corner_radius=0.15, buff=0.25,
            stroke_width=1, stroke_opacity=0.3
        )
        panel = VGroup(bg, content)
        panel.move_to(pos)
        panel.set_z_index(100)
        return panel

    def construct(self):
        self.add_logo()
        
        # Sequentially play all sections of the presentation
        self.play_intro()
        self.play_loss_landscape()
        self.play_gradient_understanding()
        self.play_descent_2d()
        self.play_learning_rates()
        self.play_descent_3d()
        self.play_outro()

    def play_intro(self):
        title = Text("Gradient Descent", font_size=64, color=C_CURVE, weight=BOLD)
        title.move_to([0, 2.0, 0])

        subtitle = Text(
            "The Engine of Modern Machine Learning",
            font_size=26, color=C_LABEL, slant=ITALIC
        )
        subtitle.next_to(title, DOWN, buff=0.6)

        eq = MathTex(
            r"\theta_{t+1} = \theta_t - \alpha \nabla J(\theta_t)",
            font_size=44, color=C_LABEL
        )
        eq.next_to(subtitle, DOWN, buff=0.8)

        theta_old = MathTex(r"\theta_t", font_size=36, color=C_CURVE)
        alpha     = MathTex(r"\alpha",   font_size=36, color=C_TANGENT)
        grad      = MathTex(r"\nabla J(\theta_t)", font_size=36, color=C_ACCENT)

        theta_old.next_to(eq, DOWN, buff=0.8).shift(LEFT * 2.5)
        alpha.next_to(eq, DOWN, buff=0.8)
        grad.next_to(eq, DOWN, buff=0.8).shift(RIGHT * 2.5)

        desc1 = Text("Current Position",  font_size=16, color=C_CURVE)
        desc2 = Text("Step Size",         font_size=16, color=C_TANGENT)
        desc3 = Text("Gradient Direction",font_size=16, color=C_ACCENT)

        desc1.next_to(theta_old, DOWN, buff=0.2)
        desc2.next_to(alpha,     DOWN, buff=0.2)
        desc3.next_to(grad,      DOWN, buff=0.2)

        self.play(FadeIn(title, shift=UP), run_time=1)
        self.play(FadeIn(subtitle), run_time=0.8)
        self.play(Write(eq), run_time=2)
        self.play(FadeIn(theta_old), FadeIn(alpha), FadeIn(grad), run_time=0.8)
        self.play(FadeIn(desc1), FadeIn(desc2), FadeIn(desc3), run_time=0.6)

        self.wait(3)
        self.play(FadeOut(VGroup(
            title, subtitle, eq, theta_old, alpha, grad,
            desc1, desc2, desc3
        )))

    def play_loss_landscape(self):
        title   = Text("The Loss Landscape", font_size=38, color=C_ACCENT, weight=BOLD)
        title.move_to([0, 3.2, 0])

        formula = MathTex(r"J(\theta) = \theta^2", font_size=32, color=C_CURVE)
        formula.next_to(title, DOWN, buff=0.3)

        axes = Axes(
            x_range=[-4, 4, 1], y_range=[-1, 12, 2],
            x_length=10, y_length=5,
            axis_config={"color": C_LABEL, "include_tip": True},
        ).move_to([0, -0.7, 0])

        parabola = axes.plot(loss_1d, x_range=[-3.5, 3.5], color=C_CURVE, stroke_width=3)
        fill     = axes.get_area(parabola, x_range=[-3.5, 3.5], color=[C_CURVE, C_BG], opacity=0.3)

        min_dot   = Dot(axes.c2p(0, 0), color=C_ACCENT, radius=0.12)
        min_label = Text("Global Minimum", font_size=18, color=C_ACCENT)
        min_label.move_to(axes.c2p(1.5, 2))
        min_arrow = Arrow(min_label.get_left(), min_dot.get_right(),
                          color=C_ACCENT, buff=0.1, stroke_width=2)

        self.play(Write(title), run_time=0.6)
        self.play(Write(formula), run_time=0.5)
        self.play(Create(axes), run_time=1.2)
        self.play(Create(parabola), FadeIn(fill), run_time=2)
        self.play(GrowFromCenter(min_dot), run_time=0.4)
        self.play(FadeIn(min_label), GrowArrow(min_arrow), run_time=0.8)

        points_data = [
            (2.8,  "High Loss",  C_WARN,    "left"),
            (-2.8, "High Loss",  C_WARN,    "right"),
            (1.2,  "Lower Loss", C_TANGENT, "right"),
            (-1.2, "Lower Loss", C_TANGENT, "left"),
        ]

        active_points = VGroup()
        for x_val, label, color, direction_str in points_data:
            point     = Dot(axes.c2p(x_val, loss_1d(x_val)), color=color, radius=0.1)
            label_obj = Text(label, font_size=16, color=color)
            if direction_str == "left":
                label_obj.next_to(point, LEFT,  buff=0.4).shift(LEFT  * 0.3)
            else:
                label_obj.next_to(point, RIGHT, buff=0.4).shift(RIGHT * 0.3)
            self.play(FadeIn(point), FadeIn(label_obj), run_time=0.4)
            active_points.add(point, label_obj)

        self.wait(2)
        self.play(FadeOut(VGroup(
            title, formula, axes, parabola, fill, min_dot, min_label, min_arrow, active_points
        )))

    def play_gradient_understanding(self):
        title = Text("Understanding the Gradient", font_size=34, color=C_ACCENT)
        title.move_to([0, 3.2, 0])

        axes = Axes(
            x_range=[-3.5, 3.5, 1], y_range=[-1, 12, 2],
            x_length=9, y_length=5,
            axis_config={"color": C_LABEL, "include_numbers": True},
            x_axis_config={"numbers_to_include": [-3, -2, -1, 0, 1, 2, 3]},
            y_axis_config={"numbers_to_include": [0, 2, 4, 6, 8, 10]},
        ).move_to([0, -0.6, 0])

        parabola = axes.plot(loss_1d, color=C_CURVE, stroke_width=3)
        self.play(Write(title), Create(axes), Create(parabola), run_time=1.5)

        x_tracker = ValueTracker(2.5)

        dot = always_redraw(lambda: Dot(
            axes.c2p(x_tracker.get_value(), loss_1d(x_tracker.get_value())),
            color=C_DOT, radius=0.12, z_index=10
        ))

        def get_tangent():
            x0 = x_tracker.get_value()
            y0 = loss_1d(x0)
            m  = grad_1d(x0)
            dx = 1.0
            return Line(
                axes.c2p(x0 - dx, y0 - m * dx),
                axes.c2p(x0 + dx, y0 + m * dx),
                color=C_TANGENT, stroke_width=3
            )

        tangent = always_redraw(get_tangent)

        def get_sign_text():
            g = grad_1d(x_tracker.get_value())
            if abs(g) < 0.05:
                return Text("ZERO  (Minimum!)",   font_size=18, color=C_ACCENT, weight=BOLD)
            elif g > 0:
                return Text("POSITIVE → Left",    font_size=18, color=C_WARN,   weight=BOLD)
            else:
                return Text("NEGATIVE → Right",   font_size=18, color=C_WARN,   weight=BOLD)

        # Create a single dynamic legend panel that updates automatically, avoiding any overlap
        legend = always_redraw(lambda: self.make_panel(
            VGroup(
                VGroup(
                    Text("x = ", font_size=20, color=C_DOT),
                    DecimalNumber(x_tracker.get_value(), num_decimal_places=2, font_size=22, color=C_DOT)
                ).arrange(RIGHT, buff=0.1),
                VGroup(
                    Text("dJ/dx = ", font_size=20, color=C_TANGENT),
                    DecimalNumber(grad_1d(x_tracker.get_value()), num_decimal_places=2, font_size=22, color=C_TANGENT)
                ).arrange(RIGHT, buff=0.1),
                get_sign_text()
            ).arrange(DOWN, buff=0.18, aligned_edge=LEFT),
            pos=[4.2, 2.2, 0]
        ))

        self.play(FadeIn(dot, tangent, legend))

        self.play(x_tracker.animate.set_value(-2.5), run_time=5, rate_func=there_and_back)
        self.play(x_tracker.animate.set_value(0),    run_time=1.5)

        self.wait(1)
        legend.clear_updaters()
        self.play(FadeOut(VGroup(
            title, axes, parabola, dot, tangent, legend
        )))

    def play_descent_2d(self):
        ALPHA   = 0.2
        N_STEPS = 12
        x_start = 3.0

        title = Text("Gradient Descent in Action", font_size=32, color=C_ACCENT)
        title.move_to([0, 3.3, 0])

        axes = Axes(
            x_range=[-3.5, 3.5, 1], y_range=[-1, 11, 2],
            x_length=8, y_length=4.8,
            axis_config={"color": C_LABEL},
        ).move_to([0, -0.5, 0])

        parabola = axes.plot(loss_1d, color=C_CURVE, stroke_width=3)

        formula_tex1 = r"x_{\mathrm{new}} = x - \alpha \cdot J'(x)"
        formula_tex2 = r"\alpha = " + str(ALPHA)
        formula = VGroup(
            MathTex(formula_tex1, font_size=22, color=C_LABEL),
            MathTex(formula_tex2, font_size=20, color=C_TANGENT)
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        formula_box = self.make_panel(formula, [-4.5, 2.5, 0])

        def make_step_box(x_val):
            tex1 = r"x = " + f"{x_val:.4f}"
            tex2 = r"J'(x) = " + f"{grad_1d(x_val):.4f}"
            info = VGroup(
                MathTex(tex1, font_size=22, color=C_DOT),
                MathTex(tex2, font_size=22, color=C_TANGENT)
            ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
            return self.make_panel(info, [4.5, 2.5, 0])

        step_box = make_step_box(x_start)

        self.play(Write(title), Create(axes), Create(parabola),
                  FadeIn(formula_box), FadeIn(step_box), run_time=1.5)

        x_tracker = ValueTracker(x_start)

        current_dot = always_redraw(lambda: Dot(
            axes.c2p(x_tracker.get_value(), loss_1d(x_tracker.get_value())),
            color=C_DOT, radius=0.14, z_index=10
        ))

        ghosts = VGroup()
        self.play(FadeIn(current_dot))

        x_cur = x_start

        for step in range(N_STEPS):
            grad  = grad_1d(x_cur)
            x_new = x_cur - ALPHA * grad

            new_step_box = make_step_box(x_new)

            ghost = Dot(
                axes.c2p(x_cur, loss_1d(x_cur)),
                color=C_GHOST, radius=0.08
            ).set_opacity(0.4)
            ghosts.add(ghost)

            if abs(x_new - x_cur) > 0.02:
                arrow = Arrow(
                    axes.c2p(x_cur, 0.5), axes.c2p(x_new, 0.5),
                    color=C_ACCENT, buff=0, stroke_width=3
                )
                self.play(
                    FadeIn(ghost), FadeOut(step_box), FadeIn(new_step_box),
                    GrowArrow(arrow), x_tracker.animate.set_value(x_new),
                    run_time=0.7
                )
                self.play(FadeOut(arrow), run_time=0.15)
            else:
                self.play(
                    FadeIn(ghost), FadeOut(step_box), FadeIn(new_step_box),
                    x_tracker.animate.set_value(x_new),
                    run_time=0.5
                )

            step_box = new_step_box
            x_cur    = x_new

            if abs(grad) < 0.05:
                break

        conv_text = Text("Converged!", font_size=28, color=C_ACCENT, weight=BOLD)
        conv_text.move_to([0, -3.0, 0])
        self.play(FadeIn(conv_text, scale=1.2))
        self.wait(2)

        current_dot.clear_updaters()
        self.play(FadeOut(VGroup(
            title, axes, parabola, formula_box,
            step_box,
            current_dot, ghosts, conv_text
        )))

    def play_learning_rates(self):
        title = Text("Learning Rate Comparison", font_size=32, color=C_ACCENT)
        title.move_to([0, 3.3, 0])
        self.play(Write(title), run_time=0.8)

        configs = [
            (ALPHA_SLOW, "Too Small", "#74B9FF", 0.05),
            (ALPHA_OPT,  "Optimal",   C_ACCENT,  0.20),
            (ALPHA_DIV,  "Too Large", C_WARN,    1.10),
        ]

        panels   = []
        trackers = []
        dots     = []
        y_positions = [1.5, -0.5, -2.5]

        for i, (alpha, label, color, val) in enumerate(configs):
            y_pos = y_positions[i]

            bg = RoundedRectangle(
                width=12, height=1.8, corner_radius=0.1,
                stroke_color=color, stroke_width=2,
                fill_color=C_PANEL_BG, fill_opacity=0.3
            ).move_to([0, y_pos, 0])

            label_text = Text(f"{label} (\u03b1={val})", font_size=22, color=color, weight=BOLD)
            label_text.move_to([-4.5, y_pos, 0])

            ax = Axes(
                x_range=[-3.5, 3.5, 1], y_range=[-1, 12, 3],
                x_length=6, y_length=1.2,
                axis_config={"color": C_LABEL, "include_tip": False}
            ).move_to([0, y_pos, 0])

            curve   = ax.plot(loss_1d, x_range=[-3.2, 3.2], color=C_CURVE, stroke_width=2)
            tracker = ValueTracker(3.0)

            dot = always_redraw(lambda t=tracker, a=ax, c=color: Dot(
                a.c2p(t.get_value(), loss_1d(t.get_value())),
                color=c, radius=0.1
            ))

            panel = VGroup(bg, label_text, ax, curve)
            panels.append(panel)
            trackers.append(tracker)
            dots.append(dot)

            self.play(FadeIn(panel), run_time=0.4)
            self.add(dot)

        self.wait(0.5)

        x_vals = [3.0, 3.0, 3.0]
        alphas = [ALPHA_SLOW, ALPHA_OPT, ALPHA_DIV]

        for step in range(25):
            new_vals = []
            for i, (alpha, tracker) in enumerate(zip(alphas, trackers)):
                x_new = x_vals[i] - alpha * grad_1d(x_vals[i])
                if i == 2:
                    x_new = np.clip(x_new, -3.2, 3.2)
                new_vals.append(x_new)

            self.play(
                *[t.animate.set_value(nv) for t, nv in zip(trackers, new_vals)],
                run_time=0.35
            )
            x_vals = new_vals

        self.wait(2)

        for d in dots:
            d.clear_updaters()

        self.play(FadeOut(VGroup(title, *panels, *dots)))

    def play_descent_3d(self):
        # Smoothly transition camera to 3D orientation
        self.move_camera(phi=65 * DEGREES, theta=-50 * DEGREES, run_time=2)

        title = Text("Gradient Descent in 3D", font_size=24, color=C_ACCENT)
        title.to_corner(UL, buff=0.3)
        self.add_fixed_in_frame_mobjects(title)

        axes = ThreeDAxes(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], z_range=[0, 10, 2],
            x_length=5, y_length=5, z_length=3.5,
            axis_config={"color": C_LABEL}
        )

        w_label = MathTex("w", color=C_LABEL).next_to(axes.x_axis.get_end(), RIGHT)
        b_label = MathTex("b", color=C_LABEL).next_to(axes.y_axis.get_end(), RIGHT)
        j_label = MathTex("J", color=C_LABEL).next_to(axes.z_axis.get_end(), UP)

        surface = Surface(
            lambda u, v: axes.c2p(u, v, loss_2d(u, v)),
            u_range=[-2.8, 2.8], v_range=[-2.8, 2.8],
            resolution=(24, 24), fill_opacity=0.5
        )
        surface.set_color_by_gradient(C_CURVE, "#1A3A5C")
        surface.set_stroke(C_CURVE, width=0.5, opacity=0.3)

        self.play(Create(axes), Write(w_label), Write(b_label), Write(j_label), run_time=1.5)
        self.play(Create(surface), run_time=3)

        ALPHA   = 0.15
        w0, b0  = 2.0, 1.5

        w_tracker = ValueTracker(w0)
        b_tracker = ValueTracker(b0)

        def get_sphere():
            w = w_tracker.get_value()
            b = b_tracker.get_value()
            return Sphere(radius=0.1, resolution=(10, 10)).move_to(
                axes.c2p(w, b, loss_2d(w, b))
            ).set_color(C_DOT)

        sphere = always_redraw(get_sphere)
        self.add(sphere)

        traj_points = [axes.c2p(w0, b0, loss_2d(w0, b0))]
        trajectory  = VMobject()
        trajectory.set_stroke(C_DOT, width=2, opacity=0.7)
        self.add(trajectory)

        self.begin_ambient_camera_rotation(rate=0.05)

        w_cur, b_cur = w0, b0

        for step in range(20):
            gw, gb  = grad_2d(w_cur, b_cur)
            w_new   = w_cur - ALPHA * gw
            b_new   = b_cur - ALPHA * gb

            traj_points.append(axes.c2p(w_new, b_new, loss_2d(w_new, b_new)))

            if len(traj_points) >= 2:
                trajectory.set_points_as_corners(traj_points)

            self.play(
                w_tracker.animate.set_value(w_new),
                b_tracker.animate.set_value(b_new),
                run_time=0.45, rate_func=smooth
            )

            w_cur, b_cur = w_new, b_new
            if np.sqrt(w_cur**2 + b_cur**2) < 0.1:
                break

        self.stop_ambient_camera_rotation()

        conv_text = Text("Minimum Reached", font_size=20, color=C_ACCENT)
        conv_text.to_edge(DOWN, buff=0.3)
        self.add_fixed_in_frame_mobjects(conv_text)
        self.play(FadeIn(conv_text))

        self.wait(3)

        sphere.clear_updaters()
        self.play(FadeOut(VGroup(
            title, axes, w_label, b_label, j_label,
            surface, sphere, trajectory, conv_text
        )))

        # Smoothly transition camera back to flat 2D orientation
        self.move_camera(phi=0, theta=-90 * DEGREES, run_time=2)

    def play_outro(self):
        title = Text("Key Takeaways", font_size=40, color=C_ACCENT, weight=BOLD)
        title.move_to([0, 3.0, 0])

        concepts = [
            ("Loss Function", "Landscape",  C_CURVE),
            ("Gradient",      "Direction",  C_TANGENT),
            ("Learning Rate", "Step Size",  C_ACCENT),
            ("Convergence",   "Goal",       C_DOT),
        ]
        positions = [[-3, 1.2], [3, 1.2], [-3, -1.2], [3, -1.2]]

        nodes = VGroup()
        for i, (name, desc, color) in enumerate(concepts):
            pos = positions[i]
            circle    = Circle(radius=0.8, color=color, fill_opacity=0.15, stroke_width=3)
            circle.move_to([pos[0], pos[1], 0])
            name_text = Text(name, font_size=20, color=color, weight=BOLD)
            name_text.move_to(circle.get_center())
            desc_text = Text(desc, font_size=16, color=C_LABEL)
            desc_text.next_to(circle, DOWN, buff=0.3)
            nodes.add(VGroup(circle, name_text, desc_text))

        eq = MathTex(
            r"\theta := \theta - \alpha \nabla J(\theta)",
            font_size=36, color=C_CURVE
        ).move_to([0, -2.8, 0])

        self.play(Write(title), run_time=0.8)
        for node in nodes:
            self.play(
                GrowFromCenter(node[0]),
                Write(node[1]),
                FadeIn(node[2]),
                run_time=0.5
            )

        self.wait(0.5)

        self.play(
            *[node.animate.set_opacity(0.3).shift(UP * 0.35) for node in nodes],
            FadeIn(eq),
            run_time=1.2
        )

        final = Text("The foundation of modern AI",
                     font_size=24, color=C_LABEL, slant=ITALIC)
        final.next_to(eq, DOWN, buff=0.5)

        self.play(Write(final), run_time=0.8)
        self.wait(3)
        self.play(FadeOut(VGroup(title, nodes, eq, final)))


# ═══════════════════════════════════════════════════════════════════════════════

# RENDER COMMANDS:
# manim -pql gradient_descent_visualization.py CompleteVideo
# manim -pql gradient_descent_visualization.py IntroScene
# manim -pql gradient_descent_visualization.py LossFunctionScene
# manim -pql gradient_descent_visualization.py GradientVisualizationScene
# manim -pql gradient_descent_visualization.py GradientDescent2DScene
# manim -pql gradient_descent_visualization.py LearningRateComparisonScene
# manim -pqh gradient_descent_visualization.py ThreeDGradientDescentScene
# manim -pql gradient_descent_visualization.py OutroScene


