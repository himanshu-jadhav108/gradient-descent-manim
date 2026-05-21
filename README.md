# 📉 Advanced Gradient Descent Visualization in Manim

A premium, production-grade mathematical animation explaining **Gradient Descent**—the optimization engine behind modern Machine Learning and Deep Learning. Built entirely with the community edition of **Manim**.

---

## 📽️ Video Preview

Watch the complete, high-fidelity visualization directly below (loops automatically, supports controls):

<div align="center">
  <video src="media\videos\gradient_descent_visualization\2160p60\CompleteVideo.mp4" controls autoplay loop width="100%" style="border-radius: 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.3); border: 1px solid #1A3A5C;">
    Your browser does not support the video tag.
  </video>
  <p><i>If the video does not autoplay, click the play button above.</i></p>
</div>

---

## 🌟 Key Visual Highlights & Chapters

This video sequences **7 meticulously crafted chapters** that build intuition from scratch:

| Chapter | Title | Visual Style & Mechanics |
| :--- | :--- | :--- |
| **1** | **The Intro** | Flat sleek dark theme showing the core update equation: $\theta_{t+1} = \theta_t - \alpha \nabla J(\theta_t)$ |
| **2** | **The Loss Landscape** | Parabolic loss landscape $J(\theta) = \theta^2$ mapped out with annotations for high vs low loss |
| **3** | **Understanding the Gradient** | Interactive, real-time tangent lines that recalculate derivatives dynamically as $x$ slides along the curve |
| **4** | **Gradient Descent in 2D** | Real-time execution of the update rule showing step-by-step descent and convergence |
| **5** | **Learning Rate Comparison** | Three comparative, parallel visual panels displaying **Too Small**, **Optimal**, and **Too Large** learning rates simultaneously |
| **6** | **Gradient Descent in 3D** | High-end 3D surface plot $J(w,b) = w^2 + b^2$ featuring smooth camera rotation and a ball rolling down to the minimum |
| **7** | **The Outro** | Concept map summarizing key takeaways: Loss Landscape, Gradient, Learning Rate, and Convergence |

---

## ⚙️ Environment Setup

This project is fully configured to run inside the local Python virtual environment `manim-env`.

### 1. Activate the Virtual Environment
Open your terminal (PowerShell is recommended on Windows) in the project directory and run:

```powershell
# Activate using PowerShell
.\manim-env\Scripts\Activate.ps1
```

*(Or use `.\manim-env\Scripts\activate.bat` in Command Prompt.)*

### 2. Verify Manim Installation
Check that `manim` is active and correct:
```powershell
manim --version
```

---

## 🎬 How to Render the Video

All visual assets and code are contained in the consolidated, fully-optimized script: **`gradient_descent_visualization.py`**.

### Render the Complete Video (Recommended)
This compiles all chapters seamlessly into a single, continuous presentation with custom cinematic camera angles.

```powershell
# Low Quality (Fast render for testing - 480p, 15fps)
manim -pql gradient_descent_visualization.py CompleteVideo

# High Quality (Production grade - 1080p, 60fps)
manim -pqh gradient_descent_visualization.py CompleteVideo
```

---

## 🧩 Render Individual Scenes
If you want to view or edit specific chapters individually, you can render them separately:

```powershell
# Chapter 1: Introduction Scene
manim -pql gradient_descent_visualization.py IntroScene

# Chapter 2: Loss Landscape Scene
manim -pql gradient_descent_visualization.py LossFunctionScene

# Chapter 3: Interactive Gradient Scene
manim -pql gradient_descent_visualization.py GradientVisualizationScene

# Chapter 4: Step-by-Step Descent Scene
manim -pql gradient_descent_visualization.py GradientDescent2DScene

# Chapter 5: Learning Rate Comparative Scene
manim -pql gradient_descent_visualization.py LearningRateComparisonScene

# Chapter 6: 3D Surface Optimization Scene
manim -pqh gradient_descent_visualization.py ThreeDGradientDescentScene

# Chapter 7: Key Takeaways Outro Scene
manim -pql gradient_descent_visualization.py OutroScene
```

---

## 🎨 Premium Aesthetics Config
The presentation features a custom-curated **Glassmorphic Cyberpunk** color scheme:
- 🌌 **Background**: `#0B0F19` (Deep Obsidian Blue)
- 🧪 **Curve**: `#00D4AA` (Luminous Teal)
- 🎯 **Points/Dot**: `#FF6B6B` (Coral Red)
- 📐 **Tangent**: `#FFD93D` (Vibrant Gold)
- 🌿 **Accent**: `#6BCB77` (Mint Green)
- ⚠️ **Warning**: `#FF4757` (Neon Red)
- 🎛️ **Panel Background**: `#151922` (Transparent Charcoal)
