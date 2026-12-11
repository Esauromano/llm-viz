import { Vec3 } from "@/src/utils/vector";
import { Phase } from "./Walkthrough";
import { commentary, IWalkthroughArgs, setInitialCamera } from "./WalkthroughTools";

export function walkthrough09_Output(args: IWalkthroughArgs) {
    let { walkthrough: wt, state } = args;

    if (wt.phase !== Phase.Input_Detail_Output) {
        return;
    }

    setInitialCamera(state, new Vec3(-20.203, 0.000, -1642.819), new Vec3(281.600, -7.900, 2.298));

    let c0 = commentary(wt, null, 0)`

Finalmente, llegamos al final del modelo. La salida del último bloque transformer pasa por una
normalización de capas y luego usamos una transformación lineal (multiplicación matricial), esta vez sin sesgo (bias).

Esta transformación final lleva cada uno de nuestros vectores columna de longitud C a longitud nvocab. Por lo tanto,
efectivamente produce una puntuación para cada palabra del vocabulario en cada una de nuestras columnas. Estas
puntuaciones tienen un nombre especial: logits.

El nombre "logits" proviene de "log-odds", es decir, el logaritmo de las razones de probabilidad (odds) de cada token. Se usa "log"
porque el softmax que aplicamos a continuación realiza una exponenciación para convertirlos en "odds" o probabilidades.

Para convertir estas puntuaciones en probabilidades bien definidas, las pasamos por una operación softmax. Ahora, para
cada columna, tenemos la probabilidad que el modelo asigna a cada palabra del vocabulario.

En este modelo en particular, ha aprendido eficazmente todas las respuestas a la pregunta de cómo ordenar
tres letras, por lo que las probabilidades están fuertemente inclinadas hacia la respuesta correcta.

Cuando avanzamos el modelo paso a paso en el tiempo, usamos las probabilidades de la última columna para determinar el
siguiente token que se agregará a la secuencia. Por ejemplo, si hemos suministrado seis tokens al modelo,
usaremos las probabilidades de salida de la 6.ª columna.

La salida de esta columna es una serie de probabilidades, y de hecho tenemos que elegir una de ellas para usarla
como la siguiente en la secuencia. Hacemos esto mediante un "muestreo de la distribución" (sampling). Es decir, elegimos
aleatoriamente un token, ponderado por su probabilidad. Por ejemplo, un token con una probabilidad de 0.9 será
elegido el 90 % de las veces.

Sin embargo, aquí existen otras opciones, como elegir siempre el token con la probabilidad más alta.

También podemos controlar la "suavidad" de la distribución usando un parámetro de temperatura. Una temperatura
más alta hará que la distribución sea más uniforme, y una temperatura más baja hará que se concentre más
en los tokens de mayor probabilidad.

Hacemos esto dividiendo los logits (la salida de la transformación lineal) entre la temperatura antes de
aplicar el softmax. Dado que la exponenciación en softmax tiene un gran efecto sobre los números grandes,
acercarlos entre sí reducirá este efecto.
`;

}
