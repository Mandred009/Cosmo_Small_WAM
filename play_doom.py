# /// script
# requires-python = ">=3.11"
# dependencies = ["vizdoom>=1.3,<2", "pygame-ce>=2.5,<3"]
# ///
"""Play a bundled ViZDoom scenario with Freedoom graphics: uv run play_doom.py."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


SCENARIOS = {
    'freedoom2': 'Freedoom 2 — opening level',
    'deathmatch': 'Deathmatch — arena combat',
    'basic': 'Basic — move sideways and hit one target',
    'defend_the_center': 'Defend the Center — turn and shoot from a fixed spot',
}
CONTROLS = ('WASD move, Left/Right turn, Space or left click fires, E uses doors and switches, '
            '1–7 select weapons, Enter restarts, Esc quits.')


def choose_scenario():
    choices = {str(number): name for number, name in enumerate(SCENARIOS, start=1)}
    for number, name in choices.items():
        print(f'{number}. {SCENARIOS[name]}')
    while True:
        selection = input('Choose a scenario [1]: ').strip() or '1'
        if selection in choices:
            return choices[selection]
        print(f'Choose a number from 1 to {len(choices)}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CONTROLS)
    parser.add_argument('--scenario', choices=SCENARIOS, help='start this scenario directly')
    args = parser.parse_args()
    try:
        scenario = args.scenario or choose_scenario()
    except (EOFError, KeyboardInterrupt):
        return

    import pygame
    import vizdoom as vzd

    keys = {
        vzd.Button.MOVE_FORWARD: pygame.K_w,
        vzd.Button.MOVE_BACKWARD: pygame.K_s,
        vzd.Button.MOVE_LEFT: pygame.K_a,
        vzd.Button.MOVE_RIGHT: pygame.K_d,
        vzd.Button.TURN_LEFT: pygame.K_LEFT,
        vzd.Button.TURN_RIGHT: pygame.K_RIGHT,
        vzd.Button.USE: pygame.K_e,
        vzd.Button.SELECT_WEAPON1: pygame.K_1,
        vzd.Button.SELECT_WEAPON2: pygame.K_2,
        vzd.Button.SELECT_WEAPON3: pygame.K_3,
        vzd.Button.SELECT_WEAPON4: pygame.K_4,
        vzd.Button.SELECT_WEAPON5: pygame.K_5,
        vzd.Button.SELECT_WEAPON6: pygame.K_6,
        vzd.Button.SELECT_WEAPON7: pygame.K_7,
    }
    game = vzd.DoomGame()
    with TemporaryDirectory(prefix='robo-doom-') as directory:
        game.load_config(str(Path(vzd.scenarios_path) / f'{scenario}.cfg'))
        game.set_doom_game_path(str(Path(vzd.install_path) / 'freedoom2.wad'))
        game.set_doom_config_path(str(Path(directory) / 'vizdoom.ini'))
        game.set_mode(vzd.Mode.PLAYER)
        game.set_window_visible(False)
        game.set_sound_enabled(False)
        game.set_audio_buffer_enabled(False)
        game.set_screen_format(vzd.ScreenFormat.CRCGCB)
        game.set_render_hud(True)

        try:
            game.init()
            buttons = game.get_available_buttons()
            pygame.display.init()
            window = pygame.display.set_mode((800, 600))
            title = f'ViZDoom | {SCENARIOS[scenario]}'
            pygame.display.set_caption(title)
            clock = pygame.time.Clock()
            print(CONTROLS, flush=True)

            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                        game.new_episode()
                        pygame.display.set_caption(title)

                if not game.is_episode_finished():
                    pressed = pygame.key.get_pressed()
                    pressed_buttons = {button for button, key in keys.items() if pressed[key]}
                    if pressed[pygame.K_SPACE] or pygame.mouse.get_pressed()[0]:
                        pressed_buttons.add(vzd.Button.ATTACK)
                    game.make_action([button in pressed_buttons for button in buttons])
                    state = game.get_state()
                    if state is None:
                        score = game.get_total_reward()
                        pygame.display.set_caption(f'{title} | Score {score:g} | Enter to restart')
                    else:
                        frame = pygame.surfarray.make_surface(state.screen_buffer.transpose(2, 1, 0))
                        pygame.transform.scale(frame, window.get_size(), window)
                        pygame.display.flip()
                clock.tick(game.get_ticrate())
        except KeyboardInterrupt:
            pass
        finally:
            pygame.quit()
            game.close()


if __name__ == '__main__':
    main()
