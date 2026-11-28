import argparse

from SRT_H.dagger import FlowDAgger, launch_dagger_gui


def main():
    parser = argparse.ArgumentParser(description = 'Launch the FlowDAgger interactive UI')
    parser.add_argument('--env', default = 'NeedleReach-v0', help = 'Environment ID (default: NeedleReach-v0)')
    parser.add_argument('--chunk', type = int, default = None)
    parser.add_argument('--pretrain-demos', '--pretrain_demos', dest = 'pretrain_demos', type = int, default = 12)
    parser.add_argument('--pretrain-steps', '--pretrain_steps', dest = 'pretrain_steps', type = int, default = 300)
    parser.add_argument('--pretrain-noise', '--pretrain_noise', dest = 'pretrain_noise', type = float, default = 0.08)
    parser.add_argument('--init-rollouts', '--init_rollouts', dest = 'init_rollouts', type = int, default = 4)
    parser.add_argument('--host', default = '127.0.0.1')
    parser.add_argument('--port', type = int, default = 7860)
    parser.add_argument('--seed', type = int, default = 0)
    parser.add_argument('--no-open', action = 'store_true', help = 'Do not open browser automatically')
    args = parser.parse_args()

    session = FlowDAgger.from_env(
        args.env,
        chunk = args.chunk,
        pretrain_demos = args.pretrain_demos,
        pretrain_steps = args.pretrain_steps,
        pretrain_noise = args.pretrain_noise,
        init_rollouts = args.init_rollouts,
        seed = args.seed,
    )
    launch_dagger_gui(session, host = args.host, port = args.port, open_browser = not args.no_open)


if __name__ == '__main__':
    main()
