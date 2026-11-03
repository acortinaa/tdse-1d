from manim import *


class Matem(Scene):
    def construct(self):
        texto = Text("Identidad de Euler:", font_size=36)
        texto.to_edge(UP)

        formula = MathTex(r"e^{i\pi} + 1 = 0", font_size=70)
        formula.set_color(YELLOW)

        self.play(Write(texto))
        self.wait(1)
        self.play(FadeIn(formula, shift=DOWN))
        self.wait(1)

        caja = SurroundingRectangle(formula, color=BLUE, corner_radius=0.0)
        self.play(Create(caja))
        self.wait(1)

        # Agrupamos mediante VGroup
        grupo = VGroup(
            texto,
            formula,
            caja,
        )
        self.play(grupo.animate.scale(0.8).to_edge(UP), run_time=1.0)
        # 4. Añadir una explicación abajo paso a paso
        explicacion = Text(
            "Considerada la fórmula más bonita de las matemáticas por los frikis.",
            font_size=32,
        )
        explicacion.to_edge(DOWN)

        self.play(FadeIn(explicacion, shift=UP))
        self.wait(2)
        grupo.add(explicacion)

        self.play(grupo.animate.scale(0.5).to_corner(UL, buff=0.2), run_time=1.0)

        # 5. Desvanecer todo ordenadamente al final
        self.play(FadeOut(grupo), FadeOut(explicacion))
        self.wait(1)
