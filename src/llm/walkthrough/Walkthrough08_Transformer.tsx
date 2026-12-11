import { Vec3 } from "@/src/utils/vector";
import { Phase } from "./Walkthrough";
import { commentary, IWalkthroughArgs, setInitialCamera } from "./WalkthroughTools";

export function walkthrough08_Transformer(args: IWalkthroughArgs) {
    let { walkthrough: wt, state } = args;

    if (wt.phase !== Phase.Input_Detail_Transformer) {
        return;
    }

    setInitialCamera(state, new Vec3(-135.531, 0.000, -353.905), new Vec3(291.100, 13.600, 5.706));

    let c0 = commentary(wt, null, 0)`

¡Y ese es un bloque transformer completo!

Estos conforman la mayor parte de cualquier modelo GPT y se repiten varias veces, de modo que la salida de un
bloque alimenta al siguiente, continuando la vía residual.

Como suele ocurrir en el aprendizaje profundo, es difícil decir exactamente qué está haciendo cada una de estas capas, pero
tenemos algunas ideas generales: las primeras capas tienden a enfocarse en aprender
características y patrones de bajo nivel, mientras que las capas posteriores aprenden a reconocer y comprender
abstracciones y relaciones de mayor nivel. En el contexto del procesamiento del lenguaje natural, las
capas inferiores podrían aprender gramática, sintaxis y asociaciones simples entre palabras, mientras que las capas superiores
podrían capturar relaciones semánticas más complejas, estructuras del discurso y significado dependiente del contexto.

`;

}
