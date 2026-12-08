"""Player-facing view of the physical game and its overhead camera."""

import tkinter as tk
from tkinter import ttk

import cv2

from robot.physical_game import EMPTY_BOARD, Phase, winning_line
from robot.teach_replay import CELLS, OBSERVATION


class GameView:
    def __init__(self, app, controller):
        self.app = app
        self.controller = controller
        self.window = tk.Toplevel(app.root)
        self.window.title('Physical Tic-Tac-Toe')
        self.window.protocol('WM_DELETE_WINDOW', app.close)
        self.window.minsize(820, 480)
        self.preview_image = None
        self.preview_stamp = None

        panel = ttk.Frame(self.window, padding=16)
        panel.pack(fill='both', expand=True)
        top = ttk.Frame(panel)
        top.pack(fill='x', pady=(0, 12))
        ttk.Label(top, text='Physical Tic-Tac-Toe', font=('TkDefaultFont', 21, 'bold')).pack(side='left')
        ttk.Button(top, text='Advanced…', command=self.open_advanced).pack(side='right')
        self.camera_button = ttk.Button(top, text='Start camera', command=controller.toggle_camera)
        self.camera_button.pack(side='right', padx=6)
        self.robot_button = ttk.Button(top, text='Connect robot', command=app.connect)
        self.robot_button.pack(side='right')

        content = ttk.Frame(panel)
        content.pack(fill='both', expand=True)
        camera = ttk.LabelFrame(content, text='Overhead camera', padding=4)
        camera.pack(side='left', fill='both', expand=True)
        self.preview = tk.Label(camera, bg='#19222d', fg='#d8e0e9', text='Camera preview unavailable')
        self.preview.pack(fill='both', expand=True)
        camera.pack_propagate(False)
        camera.configure(width=560, height=430)

        game = ttk.Frame(content, padding=(16, 0, 0, 0))
        game.pack(side='left', fill='y')
        self.turn = ttk.Label(game, font=('TkDefaultFont', 13, 'bold'))
        self.turn.pack(anchor='w')
        board = ttk.Frame(game)
        board.pack(anchor='w', pady=8)
        self.cells = []
        for row, col in CELLS:
            cell = tk.Label(board, font=('TkDefaultFont', 23, 'bold'), width=4, height=2,
                            highlightthickness=2, borderwidth=0)
            cell.grid(row=row, column=col, padx=2, pady=2)
            self.cells.append(cell)
        self.observation = ttk.Label(game)
        self.observation.pack(anchor='w')
        self.feeding = ttk.Label(game)
        self.feeding.pack(anchor='w')
        self.planned = ttk.Label(game)
        self.planned.pack(anchor='w', pady=(0, 6))
        self.detail = ttk.Label(game, wraplength=275, justify='left')
        self.detail.pack(anchor='w')
        self.clear = ttk.Button(game, text='Confirm work zone clear', command=controller.authorize)
        self.clear.pack(anchor='w', pady=8)

        actions = ttk.Frame(panel)
        actions.pack(fill='x', pady=(12, 0))
        self.start = ttk.Button(actions, text='Start Game', command=controller.new_game)
        self.start.pack(side='left')
        self.new = ttk.Button(actions, text='New Game', command=controller.new_game)
        self.new.pack(side='left', padx=6)
        self.stop = ttk.Button(actions, text='Stop', command=lambda: controller.runner.stop('Stopped by operator.'))
        self.stop.pack(side='right')

    def open_advanced(self):
        self.app.root.deiconify()
        self.app.root.lift()
        self.controller.runner.open()

    def refresh(self):
        control = self.controller
        status = control.status
        game = control.game
        board = game.board if game is not None else EMPTY_BOARD
        winner = winning_line(board)
        planned = status.destination if control.playing and game is not None else None
        for index, cell in enumerate(self.cells):
            mark = board[index]
            selected = CELLS[index] == planned
            background = '#d4efdc' if index in winner else '#fff1cf' if selected else '#edf0f4'
            border = '#d18b19' if selected else background
            cell.configure(text=mark or ' ', fg='#be292f' if mark == 'X' else '#195aaa',
                           bg=background, highlightbackground=border, highlightcolor=border)

        if control.setup:
            title = 'Getting ready'
        elif status.phase in (Phase.ERROR, Phase.CANCELLED):
            title = 'Game stopped'
        elif game is None:
            title = 'Ready to start'
        elif game.result:
            title = 'Game over'
        else:
            title = f'Move {game.move_number} · ' + ('Robot (X)' if game.turn == 'X' else 'Your turn (O)')
        self.turn.configure(text=title)
        if OBSERVATION not in control.runner.poses:
            observation = 'Teach in Advanced'
        elif control.at_observation:
            observation = 'At pose'
        elif status.phase in (Phase.MOVING_TO_OBSERVATION, Phase.RETURNING):
            observation = 'Moving to pose'
        else:
            observation = 'Away from pose'
        self.observation.configure(text=f'Observation Pose · {observation}')
        self.feeding.configure(text=control.feeding_text.get().split('  |  ', 1)[0])
        self.planned.configure(text=f'Planned move · {planned}' if planned is not None else '')
        preview = control.fresh_view()
        if status.detail:
            detail = status.detail
        elif not self.app.ready:
            detail = 'Connecting to robot…' if self.app.client.connected else 'Connect the robot.'
        elif preview is None:
            detail = control.camera_text.get() or 'Start the overhead camera.'
        else:
            detail = 'Clear the physical board before starting the game.'
        self.detail.configure(text=detail)
        self.clear.configure(state='normal' if planned is not None and status.phase == Phase.READY else 'disabled')
        active = control.runner.active
        locked = active or control.pending or control.playing
        can_start = not active and not control.setup
        self.start.configure(state='normal' if can_start and game is None and not control.pending else 'disabled')
        self.new.configure(state='normal' if can_start else 'disabled')
        self.stop.configure(state='normal' if locked and not control.runner.stop_acks else 'disabled')
        self.robot_button.configure(text='Disconnect robot' if self.app.client.connected else 'Connect robot',
                                    state='disabled' if locked else 'normal')
        self.camera_button.configure(text=control.camera_button.cget('text'), state='disabled' if locked else 'normal')
        self.update_preview(preview)

    def update_preview(self, view):
        if not self.window.winfo_viewable():
            return
        if view is None or view.frame is None:
            if self.preview_image is not None:
                self.preview.configure(image='', text='Camera preview unavailable')
                self.preview_image = self.preview_stamp = None
            return
        if view.stamp == self.preview_stamp:
            return
        width, height = view.frame.shape[1::-1]
        scale = min(1, max(200, self.preview.winfo_width()) / width,
                    max(160, self.preview.winfo_height()) / height)
        frame = cv2.resize(view.frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        ok, image = cv2.imencode('.ppm', frame)
        if ok:
            self.preview_image = tk.PhotoImage(master=self.window, data=image.tobytes(), format='PPM')
            self.preview.configure(image=self.preview_image, text='')
            self.preview_stamp = view.stamp
