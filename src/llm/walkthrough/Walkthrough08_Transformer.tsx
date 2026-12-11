import { Vec3 } from "@/src/utils/vector";
import { Phase } from "./Walkthrough";
import { IWalkthroughArgs, setInitialCamera, wtCommentary } from "./WalkthroughTools";

export function walkthrough08_Transformer(args: IWalkthroughArgs) {
    let { walkthrough: wt, state } = args;

    if (wt.phase !== Phase.Input_Detail_Transformer) {
        return;
    }

    setInitialCamera(state, new Vec3(-135.531, 0.000, -353.905), new Vec3(291.100, 13.600, 5.706));

    let c0 = wtCommentary(wt, 'wt.transformer.c0', [], null, 0);

}
