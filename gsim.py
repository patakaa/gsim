import sys
import math
import numpy as np
from collections import deque
from PyQt6.QtCore import Qt, QTimer, QPointF, QSize, QPoint
from PyQt6.QtGui import (QPainter, QColor, QPen, QBrush, QFont, QKeyEvent, 
                         QMouseEvent, QAction, QPolygonF, QPainterPath)
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QSlider, QPushButton, 
                             QStackedWidget, QFrame, QGridLayout, QDialog, 
                             QGraphicsView, QGraphicsScene, QGroupBox)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import random
import time


COMMON_BUTTON_STYLE = """
QPushButton {
    background-color: #34495e; /* Dark blue-gray */
    color: white;
    border: 2px solid #34495e;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 16px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #3c5d7c;
    border: 2px solid #3c5d7c;
}
QPushButton:pressed {
    background-color: #2a3b4d;
    border: 2px solid #2a3b4d;
}
QPushButton:disabled {
    background-color: #7f8c8d;
    color: #bdc3c7;
    border: 2px solid #7f8c8d;
}
"""


class MainMenu(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setStyleSheet("background-color: #2E2E2E;")
        
        layout = QVBoxLayout()
        title = QLabel("N Body Simulator")
        title.setFont(QFont("Arial", 24, QFont.Weight.Bold))
        title.setStyleSheet("color: #FFFFFF;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        btn_free = QPushButton("Free Simulation")
        btn_blank = QPushButton("Solar System")
        
        
        for btn in [btn_free, btn_blank]:
            btn.setStyleSheet(COMMON_BUTTON_STYLE)
            btn.setFixedSize(250, 50)
        
        btn_free.clicked.connect(lambda: self.parent().setCurrentIndex(1))
        btn_blank.setEnabled(True)
        btn_blank.clicked.connect(lambda: self.parent().setCurrentIndex(2))
        
        layout.addStretch()
        layout.addWidget(title)
        layout.addSpacing(50)
        layout.addWidget(btn_free, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(btn_blank, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()
        
        self.setLayout(layout)

    def paintEvent(self, event):
        
        painter = QPainter(self)
        rect = self.rect()
        
        base_color = QColor(30, 30, 30)
        painter.fillRect(rect, base_color)
        

        dot_radius = 4
        spacing = 30
        dot_color = QColor(40, 40, 40)
        

        painter.setBrush(dot_color)
        painter.setPen(Qt.PenStyle.NoPen)  
        for x in range(0, rect.width(), spacing):
            for y in range(0, rect.height(), spacing):
                painter.drawEllipse(x, y, dot_radius, dot_radius)
        
        super().paintEvent(event)


class EnergyWindow(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Energy Graph")
        self.figure = plt.figure(facecolor='#2E2E2E')
        self.canvas = FigureCanvas(self.figure)
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        self.init_plot()

    def init_plot(self):
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#2E2E2E')
        self.ke_line, = self.ax.plot([], [], label='Kinetic', color='#FF5555')
        self.pe_line, = self.ax.plot([], [], label='Potential', color='#5555FF')
        self.te_line, = self.ax.plot([], [], label='Total', color='#55FF55', linestyle='--')
        
        for spine in self.ax.spines.values():
            spine.set_color('white')
        self.ax.tick_params(colors='white')
        self.ax.xaxis.label.set_color('white')
        self.ax.yaxis.label.set_color('white')
        self.ax.title.set_color('white')
        self.ax.legend(facecolor='#404040', edgecolor='none', labelcolor='white')
        
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("Energy")

    def update_plot(self, times, ke, pe):
        self.ke_line.set_data(times, ke)
        self.pe_line.set_data(times, pe)
        self.te_line.set_data(times, np.add(ke, pe))
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw()

class Body:
    def __init__(self, pos, vel, mass, color):
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.array(vel, dtype=np.float64)
        self.mass = mass
        self.radius = max(2, math.log(mass) * 2)
        self.color = color
        self.trail = deque(maxlen=50)
        self.acc = np.zeros(2, dtype=np.float64)
        self.update_trail()

    def update_trail(self):
        self.trail.append(tuple(self.pos))

class SimulationWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.bodies = []
        self.G = 1000
        self.dt = 0.1
        self.speed_factor = 1.0
        self.scale = 2.0
        self.placing_field = False
        self.field_grid = []
        self.offset = QPointF(0, 0)
        self.drag_start = None
        self.drag_end = None
        self.show_vectors = True
        self.show_field = False
        self.trail_length = 50
        self.add_mass = 100
        self.sim_running = True
        self.energy_history = {'time': [], 'ke': [], 'pe': []}
        self.start_time = 0
        self.pan = QPointF(0, 0)
        self.field_grid = []
        self.velocity_scale = 0.2
        self.energy_window = None    #Properties of the simulation
        
        
        self.exit_button = QPushButton("Exit", self)
        self.exit_button.setStyleSheet(COMMON_BUTTON_STYLE)
        self.exit_button.setFixedSize(80, 35)
        self.exit_button.clicked.connect(self.go_to_main_menu)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_sim)  #runs subroutine every (16ms)
        self.timer.start(16)

    def update_sim(self):
        if self.sim_running:
            self.rk4_integration()
            self.update()

    def rk4_integration(self):
        if not self.bodies:
            return

        dt = self.dt
        bodies = self.bodies
        n = len(bodies)
        
        k1_pos = [np.copy(b.pos) for b in bodies]
        k1_vel = [np.copy(b.vel) for b in bodies]
        k1_acc = [self.calculate_acceleration(i, bodies) for i in range(n)]
        
        k2_pos = [pos + 0.5 * dt * vel for pos, vel in zip(k1_pos, k1_vel)]
        k2_vel = [vel + 0.5 * dt * acc for vel, acc in zip(k1_vel, k1_acc)]
        k2_bodies = [Body(pos, vel, b.mass, b.color) 
                    for b, pos, vel in zip(bodies, k2_pos, k2_vel)]
        k2_acc = [self.calculate_acceleration(i, k2_bodies) for i in range(n)]
        
        k3_pos = [pos + 0.5 * dt * vel for pos, vel in zip(k1_pos, k2_vel)]
        k3_vel = [vel + 0.5 * dt * acc for vel, acc in zip(k1_vel, k2_acc)]
        k3_bodies = [Body(pos, vel, b.mass, b.color) 
                    for b, pos, vel in zip(bodies, k3_pos, k3_vel)]
        k3_acc = [self.calculate_acceleration(i, k3_bodies) for i in range(n)]
        
        k4_pos = [pos + dt * vel for pos, vel in zip(k1_pos, k3_vel)]
        k4_vel = [vel + dt * acc for vel, acc in zip(k1_vel, k3_acc)]
        k4_bodies = [Body(pos, vel, b.mass, b.color) 
                    for b, pos, vel in zip(bodies, k4_pos, k4_vel)]
        k4_acc = [self.calculate_acceleration(i, k4_bodies) for i in range(n)]
        
        for i in range(n):
            bodies[i].pos += (dt / 6) * (k1_vel[i] + 2*k2_vel[i] + 2*k3_vel[i] + k4_vel[i])
            bodies[i].vel += (dt / 6) * (k1_acc[i] + 2*k2_acc[i] + 2*k3_acc[i] + k4_acc[i])
            bodies[i].update_trail()

        self.calculate_energies()

    def calculate_acceleration(self, index, bodies):
        acc = np.zeros(2)
        for i, body in enumerate(bodies):
            if i != index:
                r_vec = bodies[index].pos - body.pos
                r_mag = np.linalg.norm(r_vec)
                if r_mag == 0:
                    continue
                acc += (-self.G * body.mass / r_mag**3) * r_vec
        return acc

    def handle_collisions(self):
        to_remove = set()
        for i in range(len(self.bodies)):
            for j in range(i+1, len(self.bodies)):
                if i in to_remove or j in to_remove:
                    continue
                
                b1 = self.bodies[i]
                b2 = self.bodies[j]
                dist = np.linalg.norm(b1.pos - b2.pos)
                if dist < (b1.radius + b2.radius):
                    total_mass = b1.mass + b2.mass
                    new_vel = (b1.mass*b1.vel + b2.mass*b2.vel) / total_mass
                    new_pos = (b1.mass*b1.pos + b2.mass*b2.pos) / total_mass
                    new_color = QColor(
                        (b1.color.red() + b2.color.red())//2,
                        (b1.color.green() + b2.color.green())//2,
                        (b1.color.blue() + b2.color.blue())//2
                    )
                    
                    new_body = Body(new_pos, new_vel, total_mass, new_color)
                    self.bodies.append(new_body)
                    to_remove.update([i, j])

        self.bodies = [b for idx, b in enumerate(self.bodies) 
                      if idx not in to_remove]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        
        center = QPointF(self.width()/2, self.height()/2)
        painter.translate(center + self.offset)
        painter.scale(self.scale, self.scale)
        
        if self.show_field:
            self.draw_gravitational_field(painter)
        
        for body in self.bodies:
            if len(body.trail) > 1:
                painter.setPen(QPen(body.color.darker(200), 1))
                path = QPolygonF([QPointF(*p) for p in body.trail])
                painter.drawPolyline(path)
            
            painter.setBrush(QBrush(body.color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(*body.pos), body.radius, body.radius)
            
            if self.show_vectors:
                vel_end = body.pos + body.vel * 0.1
                painter.setPen(QPen(Qt.GlobalColor.cyan, 1))
                painter.drawLine(QPointF(*body.pos), QPointF(*vel_end))
            if self.show_vectors:
            
                vel_end = body.pos + body.vel * 0.1
                painter.setPen(QPen(Qt.GlobalColor.cyan, 1))
                painter.drawLine(QPointF(*body.pos), QPointF(*vel_end))
                
            
                force_scale = 0.1
                force_end = body.pos + body.acc * force_scale
                painter.setPen(QPen(Qt.GlobalColor.red, 1))
                painter.drawLine(QPointF(*body.pos), QPointF(*force_end))
        if self.drag_start and self.drag_end:
            painter.setPen(QPen(Qt.GlobalColor.white, 1, Qt.PenStyle.DashLine))
            painter.drawLine(self.drag_start, self.drag_end)
            painter.setBrush(QBrush(QColor(255, 255, 255, 100)))
            painter.drawEllipse(self.drag_start, 5, 5)
    def generate_field_grid_around(self, center, size=400, step=30):
        x_center, y_center = center
        self.field_grid = [
            (x_center + x, y_center + y)
            for x in range(-size, size + 1, step)
            for y in range(-size, size + 1, step)
        ]
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.exit_button.move(10, 10)    
    def go_to_main_menu(self):
        parent = self.parent()
        while parent:
            if isinstance(parent, QStackedWidget):
                parent.setCurrentIndex(0)
                break
            parent = parent.parent()
    def draw_gravitational_field(self, painter):
        painter.setPen(QPen(QColor(0, 255, 0, 100), 1))
        arrow_size = 5
        for point in self.field_grid:
            field = self.calculate_gravitational_field(point)
            if np.linalg.norm(field) < 1e-3:
                continue
            direction = field / np.linalg.norm(field)
            end = point + direction * 20
            painter.drawLine(QPointF(*point), QPointF(*end))
            
            angle = math.atan2(direction[1], direction[0])
            points = [
                end,
                end - arrow_size * np.array([math.cos(angle + math.pi/6), 
                                               math.sin(angle + math.pi/6)]),
                end - arrow_size * np.array([math.cos(angle - math.pi/6), 
                                               math.sin(angle - math.pi/6)])
            ]
            painter.drawPolygon(QPolygonF([QPointF(*p) for p in points]))
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.placing_field:
                # Handle field placement
                pos = self.transform_point(event.position())
                self.generate_field_grid_around((pos.x(), pos.y()))
                self.update()
            else:
                pos = self.transform_point(event.position())
                self.drag_start = pos
                self.drag_end = pos
            
    def mouseMoveEvent(self, event):
        if self.drag_start:
            self.drag_end = self.transform_point(event.position())
            self.update()
            
    def mouseReleaseEvent(self, event):
        if self.drag_start and event.button() == Qt.MouseButton.LeftButton:
            start = np.array([self.drag_start.x(), self.drag_start.y()])
            end = np.array([self.drag_end.x(), self.drag_end.y()])
            velocity = (start - end) * self.velocity_scale
            color = QColor(255, 255, 255)
            color.setHsv((len(self.bodies) * 30) % 360, 150, 200)
            self.bodies.append(Body(start, velocity, self.add_mass, color))
            self.drag_start = None
            self.drag_end = None
            self.update()
    def keyPressEvent(self, event):
        speed = 10 / self.scale
        if event.key() == Qt.Key.Key_Left:
            self.offset += QPointF(speed, 0)
        elif event.key() == Qt.Key.Key_Right:
            self.offset += QPointF(-speed, 0)
        elif event.key() == Qt.Key.Key_Up:
            self.offset += QPointF(0, speed)
        elif event.key() == Qt.Key.Key_Down:
            self.offset += QPointF(0, -speed)
        self.update()
    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        zoom_factor = 1.1 if delta > 0 else 0.9
        self.scale *= zoom_factor
        self.update()
    def transform_point(self, point):
        center = QPointF(self.width()/2, self.height()/2)
        transformed = (QPointF(point) - center - self.offset) / self.scale
        return transformed
    def calculate_energies(self):
        ke = 0.0
        pe = 0.0
        for i, b1 in enumerate(self.bodies):
            ke += 0.5 * b1.mass * np.linalg.norm(b1.vel)**2
            for b2 in self.bodies[i+1:]:
                r = np.linalg.norm(b1.pos - b2.pos)
                pe += -self.G * b1.mass * b2.mass / r
                
        t = self.start_time
        self.energy_history['time'].append(t)
        self.energy_history['ke'].append(ke)
        self.energy_history['pe'].append(pe)
        self.start_time += self.dt

        if self.energy_window is not None and self.energy_window.isVisible():
            self.energy_window.update_plot(self.energy_history['time'], 
                                           self.energy_history['ke'], 
                                           self.energy_history['pe'])
    def calculate_gravitational_field(self, pos):
        field = np.zeros(2)
        for body in self.bodies:
            r_vec = np.array([pos[0] - body.pos[0],
                              pos[1] - body.pos[1]])
            r_mag = np.linalg.norm(r_vec)
            if r_mag == 0:
                continue
            field += (self.G * body.mass / r_mag**3) * r_vec
        return field
    def reset_simulation(self):
        self.bodies.clear()
        self.energy_history = {'time': [], 'ke': [], 'pe': []}
        self.start_time = 0
        self.update()

class SolarSystemWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.planets = []
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(30)
        self.scale = 0.5
        self.offset = QPointF(0, 0)
        self.hovered_planet = None
        self.info_box = QLabel(self)
        self.info_box.setStyleSheet("""
            background: rgba(30, 30, 30, 220);
            color: white;
            padding: 8px;
            border-radius: 5px;
        """)
        self.info_box.hide()
        self.offset = QPointF(0,0)
        self.init_solar_system()
        
        self.exit_button = QPushButton("Exit", self)
        self.exit_button.setStyleSheet(COMMON_BUTTON_STYLE)
        self.exit_button.setFixedSize(250, 50)
        self.exit_button.clicked.connect(self.go_to_main_menu)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.exit_button.move(10, 10)

    def go_to_main_menu(self):
        self.parent().setCurrentIndex(0)

    def init_solar_system(self):
        AU = 150
        planet_data = [
            {
                "name": "Mercury",
                "color": QColor(203, 143, 110),
                "a": 0.387 * AU,
                "e": 0.2056,
                "T": 88,
                "mass": 3.285e23,
                "radius": 2439.7,
                "type": "Terrestrial",
                "moons": 0,
                "albedo": 0.088,
                "axial_tilt": 0.034,
                "fun_fact": "Smallest planet in the Solar System."
            },
            {
                "name": "Venus",
                "color": QColor(237, 201, 134),
                "a": 0.723 * AU,
                "e": 0.0068,
                "T": 224.7,
                "mass": 4.867e24,
                "radius": 6051.8,
                "type": "Terrestrial",
                "moons": 0,
                "albedo": 0.77,
                "axial_tilt": 177.4,
                "fun_fact": "Rotates in the opposite direction compared to most planets."
            },
            {
                "name": "Earth",
                "color": QColor(100, 149, 237),
                "a": 1.0 * AU,
                "e": 0.0167,
                "T": 365.25,
                "mass": 5.972e24,
                "radius": 6371,
                "type": "Terrestrial",
                "moons": 1,
                "albedo": 0.306,
                "axial_tilt": 23.44,
                "fun_fact": "The only known planet to support life."
            },
            {
                "name": "Mars",
                "color": QColor(188, 39, 50),
                "a": 1.524 * AU,
                "e": 0.0934,
                "T": 687,
                "mass": 6.39e23,
                "radius": 3389.5,
                "type": "Terrestrial",
                "moons": 2,
                "albedo": 0.25,
                "axial_tilt": 25.19,
                "fun_fact": "Home to Olympus Mons, the tallest volcano in the Solar System."
            },
            {
                "name": "Jupiter",
                "color": QColor(210, 180, 140),
                "a": 5.203 * AU,
                "e": 0.0489,
                "T": 4331,
                "mass": 1.898e27,
                "radius": 69911,
                "type": "Gas Giant",
                "moons": 79,
                "albedo": 0.343,
                "axial_tilt": 3.13,
                "fun_fact": "The largest planet, featuring the persistent Great Red Spot storm."
            },
            {
                "name": "Saturn",
                "color": QColor(222, 184, 135),
                "a": 9.537 * AU,
                "e": 0.0565,
                "T": 10759,
                "mass": 5.683e26,
                "radius": 58232,
                "type": "Gas Giant",
                "moons": 82,
                "albedo": 0.47,
                "axial_tilt": 26.73,
                "fun_fact": "Renowned for its stunning and extensive ring system."
            },
            {
                "name": "Uranus",
                "color": QColor(175, 238, 238),
                "a": 19.191 * AU,
                "e": 0.046,
                "T": 30687,
                "mass": 8.681e25,
                "radius": 25362,
                "type": "Ice Giant",
                "moons": 27,
                "albedo": 0.51,
                "axial_tilt": 97.77,
                "fun_fact": "Rotates on its side, resulting in extreme seasonal variations."
            },
            {
                "name": "Neptune",
                "color": QColor(72, 61, 139),
                "a": 30.07 * AU,
                "e": 0.009,
                "T": 60190,
                "mass": 1.024e26,
                "radius": 24622,
                "type": "Ice Giant",
                "moons": 14,
                "albedo": 0.29,
                "axial_tilt": 28.32,
                "fun_fact": "Exhibits the fastest winds in the Solar System."
            }
        ]
        for data in planet_data:
            planet = Planet(data, sun_mass=1.989e30)
            self.planets.append(planet)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(10, 10, 30))
        
        center = QPointF(self.rect().center()) + self.offset
        painter.translate(center)
        painter.scale(self.scale, self.scale)
        
        painter.setPen(QPen(QColor(100, 100, 150, 50), 1))
        for planet in self.planets:
            path = QPainterPath()
            a = planet.a
            b = a * math.sqrt(1 - planet.e**2)
            path.addEllipse(QPointF(0, 0), a, b)
            painter.drawPath(path)
        painter.setBrush(QColor(255, 255, 100))
        painter.drawEllipse(QPointF(0, 0), 20, 20)
        
        current_time = time.time()
        for planet in self.planets:
            pos = planet.get_position(current_time)
            painter.setBrush(planet.color)
            painter.drawEllipse(QPointF(pos.x(), pos.y()), planet.radius/1000, planet.radius/1000)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        center = QPointF(self.rect().center()) + self.offset
        scaled_pos = (QPointF(pos) - center) / self.scale
        
        self.hovered_planet = None
        for planet in self.planets:
            planet_pos = planet.get_position(time.time())
            distance = math.hypot(scaled_pos.x() - planet_pos.x(), 
                                  scaled_pos.y() - planet_pos.y())
            if distance < planet.radius/500:
                self.hovered_planet = planet
                self.show_planet_info(planet, pos)
                break
        
        if not self.hovered_planet:
            self.info_box.hide()

    def show_planet_info(self, planet, pos):
        x = int(pos.x())
        y = int(pos.y())
        current_time = time.time()
        temp = planet.calculate_temperature(current_time)
        vel = planet.calculate_velocity(current_time)
        info = f"""
        <b>{planet.name}</b><br>
        Type: {planet.type}<br>
        Temperature: {temp:.1f} K<br>
        Velocity: {vel:.1f} km/s<br>
        Mass: {planet.mass/1e24:.2f}Ã—10Â²â´ kg<br>
        Orbital Period: {planet.T} days<br>
        Moons: {planet.moons}<br>
        <i>{planet.fun_fact}</i>
        """
        self.info_box.setText(info)
        self.info_box.move(x + 15, y + 15)
        self.info_box.adjustSize()
        self.info_box.show()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        self.scale *= 1.1 if delta > 0 else 0.9
        self.scale = max(0.1, min(2.0, self.scale))
        self.update()

class Planet:
    AU_PIXELS = 150
    AU_METERS = 1.496e11

    def __init__(self, data, sun_mass):
        self.__dict__.update(data)
        self.sun_mass = sun_mass
        self.start_time = time.time()
        self.b = self.a * math.sqrt(1 - self.e**2)
        self.omega = random.uniform(0, 2*math.pi)

    def get_position(self, current_time):
        t_days = (current_time - self.start_time) / 86400.0
        t = t_days % self.T
        angle = (2 * math.pi * t / self.T) + self.omega
        
        x = self.a * math.cos(angle)
        y = self.b * math.sin(angle)
        
        inc = math.radians(self.get_inclination())
        return QPointF(
            x * math.cos(inc) - y * math.sin(inc),
            x * math.sin(inc) + y * math.cos(inc)
        )

    def get_distance_from_sun(self, current_time):
        pos = self.get_position(current_time)
        return math.hypot(pos.x(), pos.y())

    def calculate_velocity(self, current_time):
        r_pixels = self.get_distance_from_sun(current_time)
        r_meters = (r_pixels / self.AU_PIXELS) * self.AU_METERS
        a_meters = (self.a / self.AU_PIXELS) * self.AU_METERS
        v = math.sqrt(6.674e-11 * self.sun_mass * (2 / r_meters - 1 / a_meters))
        return v / 1000

    def calculate_temperature(self, current_time):
        r_pixels = self.get_distance_from_sun(current_time)
        r_meters = (r_pixels / self.AU_PIXELS) * self.AU_METERS
        a_meters = (self.a / self.AU_PIXELS) * self.AU_METERS
        I = 1361 * (a_meters / r_meters)**2
        T = (I * (1 - self.albedo) / (4 * 5.67e-8))**0.25
        return T

    def get_inclination(self):
        return {
            "Mercury": 7.0,
            "Venus": 3.4,
            "Earth": 0.0,
            "Mars": 1.85
        }.get(self.name, 0.0)

class ControlPanel(QWidget):
    def __init__(self, sim_widget):
        super().__init__()
        self.sim_widget = sim_widget
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        
        group = QGroupBox("Simulation Controls")
        group.setStyleSheet("QGroupBox { color: white; border: 1px solid #555; border-radius: 5px; margin-top: 10px; }"
                            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; }")
        grid = QGridLayout()
        
        self.btn_toggle = QPushButton("Pause")
        self.btn_toggle.setStyleSheet(COMMON_BUTTON_STYLE)
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.clicked.connect(self.toggle_sim)
        btn_preset1 = QPushButton("Binary Orbit")
        btn_preset1.setStyleSheet(COMMON_BUTTON_STYLE)
        btn_preset1.clicked.connect(self.set_preset_binary)
        btn_fieldplace = QPushButton("Place Field")
        btn_fieldplace.setStyleSheet(COMMON_BUTTON_STYLE)
        btn_fieldplace.setCheckable(True)
        btn_fieldplace.clicked.connect(self.toggle_field_mode)
        
        # Update button text based on state
        self.btn_fieldplace = btn_fieldplace
        btn_preset2 = QPushButton("Star & Planet")
        btn_preset2.setStyleSheet(COMMON_BUTTON_STYLE)
        btn_preset2.clicked.connect(self.set_preset_star_planet)
        
        grid.addWidget(btn_preset1, 3, 0)
        
        grid.addWidget(btn_preset2, 3, 1)
        
        btn_reset = QPushButton("Reset")
        btn_reset.setStyleSheet(COMMON_BUTTON_STYLE)
        btn_reset.clicked.connect(self.sim_widget.reset_simulation)
        
        btn_vectors = QPushButton("Toggle Vectors")
        btn_vectors.setStyleSheet(COMMON_BUTTON_STYLE)
        btn_vectors.clicked.connect(lambda: setattr(self.sim_widget, 'show_vectors', not self.sim_widget.show_vectors))
        
        btn_field = QPushButton("Toggle Field")
        btn_field.setStyleSheet(COMMON_BUTTON_STYLE)
        btn_field.clicked.connect(lambda: setattr(self.sim_widget, 'show_field', not self.sim_widget.show_field))
        
        btn_energy = QPushButton("Show Energy Graph")
        btn_energy.setStyleSheet(COMMON_BUTTON_STYLE)
        btn_energy.clicked.connect(self.show_energy_graph)
        
        grid.addWidget(self.btn_toggle, 0, 0)
        grid.addWidget(btn_reset, 0, 1)
        grid.addWidget(btn_vectors, 1, 0)
        grid.addWidget(btn_field, 1, 1)
        grid.addWidget(btn_energy, 2, 0, 1, 2)
        grid.addWidget(btn_fieldplace, 4, 0, 1, 2)
        group.setLayout(grid)
        layout.addWidget(group)
        
        sliders = [
            ("G Constant", 0, 5000, 1000, self.set_g),
            ("Simulation Speed", 1, 100, 10, self.set_speed_factor),
            ("Add Mass", 10, 1000, 100, self.set_add_mass),
            ("Trail Length", 10, 100, 50, self.set_trail_length)
        ]
        
        for title, min_val, max_val, default, callback in sliders:
            group_slider = QGroupBox(title)
            group_slider.setStyleSheet("color: white;")
            vbox = QVBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(default)
            slider.valueChanged.connect(callback)
            vbox.addWidget(slider)
            group_slider.setLayout(vbox)
            layout.addWidget(group_slider)
        
        layout.addStretch()
        self.setLayout(layout)
        self.energy_window = None
    def set_speed_factor(self, value):
        self.sim_widget.speed_factor = value / 10.0 
    def toggle_sim(self):
        self.sim_widget.sim_running = not self.sim_widget.sim_running
        self.btn_toggle.setText("Resume" if not self.sim_widget.sim_running else "Pause")
    def set_preset_binary(self):
        self.sim_widget.reset_simulation()
        mass = 10000
        separation = 200
        pos1 = (-separation/2, 0)
        pos2 = (separation/2, 0)
        v = math.sqrt((self.sim_widget.G * mass) / (2 * separation))
        self.sim_widget.bodies.extend([
            Body(pos1, (0, v), mass, QColor(100, 200, 255)),
            Body(pos2, (0, -v), mass, QColor(255, 100, 100))
        ])
        self.sim_widget.update()
    def toggle_field_mode(self):
        """Toggle field placement mode and update button text"""
        self.sim_widget.placing_field = not self.sim_widget.placing_field
        self.btn_fieldplace.setText(
            "Placing Field..." if self.sim_widget.placing_field 
            else "Place Field"
        )
    def set_preset_star_planet(self):
        self.sim_widget.reset_simulation()
        star_mass = 50000
        planet_mass = 100
        planet_distance = 300
        v = math.sqrt((self.sim_widget.G * star_mass) / planet_distance)
        self.sim_widget.bodies.extend([
            Body((0, 0), (0, 0), star_mass, QColor(255, 255, 100)),
            Body((planet_distance, 0), (0, v), planet_mass, QColor(100, 150, 255))
        ])
        self.sim_widget.update()

    def show_energy_graph(self):
        if not self.energy_window:
            self.energy_window = EnergyWindow()
            self.sim_widget.energy_window = self.energy_window
        self.energy_window.show()

    def set_g(self, value):
        self.sim_widget.G = value

    def set_dt(self, value):
        self.sim_widget.dt = value / 10

    def set_add_mass(self, value):
        self.sim_widget.add_mass = value

    def set_trail_length(self, value):
        for body in self.sim_widget.bodies:
            body.trail = deque(body.trail, maxlen=value)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.stack = QStackedWidget()
        self.stack.addWidget(MainMenu())
        self.init_sim_window()
        self.setCentralWidget(self.stack)
        self.setWindowTitle("N-Body Simulator")
        self.init_solar_window()
        self.setGeometry(100, 100, 1280, 720)
        self.apply_styles()

    def init_sim_window(self):
        sim_widget = SimulationWidget()
        control_panel = ControlPanel(sim_widget)
        
        container = QWidget()
        layout = QHBoxLayout()
        layout.addWidget(sim_widget, 80)
        layout.addWidget(control_panel, 20)
        container.setLayout(layout)
        
        self.stack.addWidget(container)

    def init_solar_window(self):
        solar_widget = SolarSystemWidget()
        self.stack.addWidget(solar_widget)

    def apply_styles(self):
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: #1E1E1E; }}
            QLabel {{ color: #FFFFFF; }}
            QPushButton {{ {COMMON_BUTTON_STYLE} }}
            QSlider::groove:horizontal {{
                height: 8px;
                background: #404040;
                border-radius: 4px;
            }}
            QSlider::handle:horizontal {{
                background: #FFFFFF;
                border: 2px solid #888;
                width: 16px;
                margin: -8px 0;
                border-radius: 8px;
            }}
            QGroupBox {{ color: #AAA; }}
        """)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())