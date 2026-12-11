import { Vec3 } from "@/src/utils/vector";
import { Phase } from "./Walkthrough";
import { IWalkthroughArgs, setInitialCamera, wtCommentary } from "./WalkthroughTools";

export function walkthrough09_Output(args: IWalkthroughArgs) {
    let { walkthrough: wt, state } = args;

    if (wt.phase !== Phase.Input_Detail_Output) {
        return;
    }

    setInitialCamera(state, new Vec3(-20.203, 0.000, -1642.819), new Vec3(281.600, -7.900, 2.298));

    let c0 = wtCommentary(wt, 'wt.output.c0', [], null, 0);

}
