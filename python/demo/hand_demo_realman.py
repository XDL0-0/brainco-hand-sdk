#!/usr/bin/env python3
"""Control a BrainCo Revo2 hand through a RealMan robot controller.

Unlike ``hand_demo.py``, this program does not scan the computer's local serial
ports. It connects to the RealMan controller over Ethernet and sends BrainCo
Modbus registers through the controller's tool RS485 port.

Examples:
    python hand_demo_realman.py 192.168.1.18
    python hand_demo_realman.py 192.168.1.18 1
    python hand_demo_realman.py 192.168.1.18 4

By default the program uses the generation-3 controller API and configures the
tool port as a Modbus RTU master at 460800 baud.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence

# Avoid matplotlib trying to create a cache in a read-only home directory when
# airo-robots imports its optional visualization dependencies.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-realman")


try:
    from airo_robots.manipulators.hardware.realman import RealmanControl
except ImportError as exception:
    raise SystemExit(
        "RealMan support is not available in this Python environment. "
        "Run this program with the environment that provides airo_robots and "
        "the RealMan Python SDK."
    ) from exception


FINGER_NAMES = ["Thumb", "ThumbAux", "Index", "Middle", "Ring", "Pinky"]

# BrainCo Revo2 Modbus register map (PRO/BASIC/TOUCH common registers).
REG_HAND_TYPE = 901
REG_AUTO_CALIBRATION = 1068
REG_POSITION_CALIBRATION = 1069
REG_FAST_POSITION = 1070
REG_ACTUAL_POSITION = 2000


class Revo2ToolModbus:
    """Revo2 register transport through the RealMan tool RS485 connector."""

    def __init__(self, arm: RealmanControl, generation: str, slave_id: int, baudrate: int) -> None:
        self.arm = arm
        self.robot = arm.robot
        self.api = arm._api
        self.generation = generation
        self.slave_id = slave_id
        self.baudrate = baudrate

    @classmethod
    def create(
        cls,
        arm: RealmanControl,
        generation: str,
        slave_id: int,
        baudrate: int,
    ) -> "Revo2ToolModbus":
        if generation == "auto":
            error_code, _ = arm.robot.rm_get_tool_rs485_mode_v4()
            if error_code == 0:
                generation = "gen4"
            elif error_code == -4:
                state = arm.robot.rm_get_tool_rs485_mode()
                RealmanHandDemo._raise_for_error(state["return_code"], "rm_get_tool_rs485_mode")
                generation = "gen3"
            else:
                RealmanHandDemo._raise_for_error(error_code, "rm_get_tool_rs485_mode_v4")
        return cls(arm, generation, slave_id, baudrate)

    def describe(self) -> None:
        voltage_error, voltage_type = self.robot.rm_get_tool_voltage()
        if voltage_error == 0:
            voltages = {0: "off", 1: "5 V", 2: "12 V", 3: "24 V"}
            print(f"Tool power output: {voltages.get(voltage_type, f'unknown ({voltage_type})')}")
            print("Power the Revo2 from a supply sized for its peak current; do not rely on RM tool power alone.")
        else:
            print(f"[WARN] Could not read tool power output (RealMan error {voltage_error})")

        if self.generation == "gen4":
            error_code, mode = self.robot.rm_get_tool_rs485_mode_v4()
            RealmanHandDemo._raise_for_error(error_code, "rm_get_tool_rs485_mode_v4")
        else:
            mode = self.robot.rm_get_tool_rs485_mode()
            RealmanHandDemo._raise_for_error(mode["return_code"], "rm_get_tool_rs485_mode")
        print(f"Tool RS485 before configuration: mode={mode['mode']}, baudrate={mode['baudrate']}")

    def configure(self) -> None:
        if self.generation == "gen4":
            # Gen4 mode 0 is raw Modbus RTU master. Mode 1 is RealMan's vendor
            # dexterous-hand abstraction and does not emit Revo2 registers.
            error_code = self.robot.rm_set_tool_rs485_mode(0, self.baudrate)
            operation = "rm_set_tool_rs485_mode(RTU master)"
        else:
            # Port 1 is the tool-interface RS485 connector on gen3 controllers.
            error_code = self.robot.rm_set_modbus_mode(1, self.baudrate, 10)
            operation = "rm_set_modbus_mode(tool RTU master)"
        RealmanHandDemo._raise_for_error(error_code, operation)
        print(f"Configured {self.generation} tool port as Modbus RTU master at {self.baudrate} baud")
        # Gen3 end-interface firmware may need a short interval before the
        # first request after changing the port mode.
        if self.generation == "gen3":
            time.sleep(0.2)

    @staticmethod
    def _registers_to_bytes(registers: Sequence[int]) -> list[int]:
        """Convert register values to the big-endian byte stream RM gen3 expects."""
        result: list[int] = []
        for value in registers:
            unsigned = int(value) & 0xFFFF
            result.extend((unsigned >> 8, unsigned & 0xFF))
        return result

    @staticmethod
    def _bytes_to_registers(data: Sequence[int], count: int) -> list[int]:
        expected = count * 2
        if len(data) < expected:
            raise RuntimeError(f"Short Modbus response: expected {expected} bytes, received {len(data)}")
        return [
            ((int(data[index]) & 0xFF) << 8) | (int(data[index + 1]) & 0xFF)
            for index in range(0, expected, 2)
        ]

    def read_holding_register(self, address: int) -> int:
        """Read one Revo2 holding register with Modbus function code 03."""
        if self.generation == "gen4":
            params = self.api.rm_modbus_rtu_read_params_t(
                address=address,
                device=self.slave_id,
                type=1,
                num=1,
            )
            error_code, values = self.robot.rm_read_modbus_rtu_holding_registers(params)
            RealmanHandDemo._raise_for_error(
                error_code,
                f"Modbus FC03 read slave={self.slave_id}, address={address}",
            )
            if not values:
                raise RuntimeError(f"Empty Modbus response for holding register {address}")
            return int(values[0]) & 0xFFFF

        params = self.api.rm_peripheral_read_write_params_t(
            port=1,
            address=address,
            device=self.slave_id,
        )
        error_code, value = self.robot.rm_read_holding_registers(params)
        RealmanHandDemo._raise_for_error(
            error_code,
            f"Modbus FC03 read slave={self.slave_id}, address={address}",
        )
        return int(value) & 0xFFFF

    def write_holding_registers(self, address: int, registers: Sequence[int]) -> None:
        values = [int(value) & 0xFFFF for value in registers]
        if not values:
            raise ValueError("At least one register must be written")

        if self.generation == "gen4":
            params = self.api.rm_modbus_rtu_write_params_t(
                address=address,
                device=self.slave_id,
                type=1,
                num=len(values),
                data=values,
            )
            error_code = self.robot.rm_write_modbus_rtu_registers(params)
        else:
            if len(values) == 1:
                # RM gen3 single-register APIs ignore `num`; leave it unset as
                # required by the API documentation.
                params = self.api.rm_peripheral_read_write_params_t(
                    port=1,
                    address=address,
                    device=self.slave_id,
                )
                error_code = self.robot.rm_write_single_register(params, values[0])
            else:
                params = self.api.rm_peripheral_read_write_params_t(
                    port=1,
                    address=address,
                    device=self.slave_id,
                    num=len(values),
                )
                error_code = self.robot.rm_write_registers(params, self._registers_to_bytes(values))
        RealmanHandDemo._raise_for_error(error_code, f"Modbus write slave={self.slave_id}, address={address}")

    def read_positions(self) -> list[int]:
        if self.generation == "gen4":
            params = self.api.rm_modbus_rtu_read_params_t(
                address=REG_ACTUAL_POSITION,
                device=self.slave_id,
                type=1,
                num=6,
            )
            error_code, positions = self.robot.rm_read_modbus_rtu_input_registers(params)
            RealmanHandDemo._raise_for_error(
                error_code,
                f"Modbus FC04 read slave={self.slave_id}, address={REG_ACTUAL_POSITION}",
            )
            if len(positions) < 6:
                raise RuntimeError(
                    f"Short Modbus response: expected 6 registers, received {len(positions)}"
                )
            positions = [int(value) & 0xFFFF for value in positions[:6]]
        else:
            # Some gen3 controller/API combinations reject the bulk helper
            # rm_read_multiple_input_registers even though the Revo2 supports
            # FC04 with quantity=6. Reading the same six FC04 registers one at
            # a time is slower but is reliable across gen3 firmware versions.
            positions = []
            for offset in range(6):
                address = REG_ACTUAL_POSITION + offset
                params = self.api.rm_peripheral_read_write_params_t(
                    port=1,
                    address=address,
                    device=self.slave_id,
                )
                error_code, value = self.robot.rm_read_input_registers(params)
                RealmanHandDemo._raise_for_error(
                    error_code,
                    f"Modbus FC04 read slave={self.slave_id}, address={address}",
                )
                positions.append(int(value) & 0xFFFF)
        return list(positions)

    def set_positions(self, positions: Sequence[int]) -> None:
        """Write Revo2 fast-position registers 1070 through 1072."""
        if len(positions) != 6:
            raise ValueError(f"Expected 6 hand positions, received {len(positions)}")
        values = [int(value) for value in positions]
        if any(value < 0 or value > 1000 for value in values):
            raise ValueError("Hand positions must be in the range 0..1000")
        percentages = [(value + 5) // 10 for value in values]
        flex, aux, index, middle, ring, pinky = percentages
        # The protocol defines byte0/byte1 as Aux/Flex, Index/Middle,
        # Ring/Pinky. RM gen3 transmits each uint16 high byte first.
        registers = [(aux << 8) | flex, (index << 8) | middle, (ring << 8) | pinky]
        self.write_holding_registers(REG_FAST_POSITION, registers)

    def calibrate(self) -> None:
        """Run manual calibration while preserving the auto-calibration setting.

        BrainCo specifies that register 1069 is effective only while register
        1068 is zero. Temporarily disable auto-calibration when necessary.
        """
        auto_calibration = self.read_holding_register(REG_AUTO_CALIBRATION)
        if auto_calibration not in (0, 1):
            raise RuntimeError(
                f"Unexpected auto-calibration value {auto_calibration} in register "
                f"{REG_AUTO_CALIBRATION}"
            )

        print("Triggering Revo2 position calibration...")
        if auto_calibration:
            self.write_holding_registers(REG_AUTO_CALIBRATION, [0])
            time.sleep(0.1)
        try:
            self.write_holding_registers(REG_POSITION_CALIBRATION, [1])
            time.sleep(5.0)
        finally:
            if auto_calibration:
                self.write_holding_registers(REG_AUTO_CALIBRATION, [1])

    def probe(self) -> None:
        """Verify a simple FC03 exchange before the multi-register FC04 read."""
        hand_type = self.read_holding_register(REG_HAND_TYPE)
        hand_names = {1: "right", 2: "left"}
        if hand_type not in hand_names:
            raise RuntimeError(
                f"Unexpected hand type {hand_type} in Revo2 register {REG_HAND_TYPE}"
            )
        print(f"Revo2 FC03 communication OK; detected {hand_names[hand_type]} hand")

    def detect_slave_id(self, candidates: Sequence[int] = (127, 126)) -> int:
        """Probe the documented right/left factory IDs and select the responder."""
        failures: list[str] = []
        for candidate in candidates:
            self.slave_id = int(candidate)
            try:
                self.probe()
                return self.slave_id
            except RuntimeError as exception:
                failures.append(f"{candidate}: {exception}")
        attempts = "; ".join(failures)
        raise RuntimeError(f"No Revo2 responded at factory slave IDs 127 or 126 ({attempts})")


class RealmanHandDemo:
    """Small compatibility demo for the hand behind the RM tool RS485 port."""

    def __init__(
        self,
        arm: RealmanControl,
        timeout: int = 5,
        modbus: Revo2ToolModbus | None = None,
    ) -> None:
        self.arm = arm
        self.timeout = timeout
        self.modbus = modbus

    @staticmethod
    def _to_realman_order(positions: Sequence[int]) -> list[int]:
        """Convert BrainCo order to the order documented by the RealMan API.

        BrainCo: [thumb flex, thumb rotation, index, middle, ring, pinky]
        RealMan: [thumb flex, index, middle, ring, pinky, thumb rotation]
        """
        if len(positions) != 6:
            raise ValueError(f"Expected 6 hand positions, received {len(positions)}")
        values = [int(value) for value in positions]
        if any(value < -1 or value > 1000 for value in values):
            raise ValueError("Hand positions must be in the range 0..1000 (or -1 to hold)")
        return [values[0], values[2], values[3], values[4], values[5], values[1]]

    @staticmethod
    def _raise_for_error(error_code: int, operation: str) -> None:
        if error_code != 0:
            hints = {
                1: (
                    "controller reported failure; check Revo2 power, slave ID, baudrate, "
                    "RS485 A/B polarity, and signal ground"
                ),
                -1: "command send failed",
                -2: (
                    "controller/RS485 response timed out; check Revo2 power, slave ID, "
                    "baudrate, RS485 A/B polarity, and signal ground"
                ),
                -3: "response could not be parsed; check RS485 signal integrity and baudrate",
                -4: "API unsupported by this controller generation, or end device type mismatch",
                -5: "blocking hand motion timed out",
            }
            hint = hints.get(error_code, "unknown RealMan SDK error")
            raise RuntimeError(f"{operation} failed ({error_code}): {hint}")

    def set_positions(self, positions: Sequence[int], *, block: bool = False) -> None:
        """Set hand positions.

        Non-blocking mode is the default because third-party hands can execute
        the command without publishing the completion state that the RealMan
        controller waits for. In that case blocking mode ends with error -5
        even though the RS485 command was accepted.
        """
        if self.modbus is not None:
            self.modbus.set_positions(positions)
            return
        realman_positions = self._to_realman_order(positions)
        result = self.arm.robot.rm_set_hand_angle(realman_positions, block, self.timeout)
        self._raise_for_error(result, "rm_set_hand_angle")

    def set_speed(self, speed: int) -> None:
        if not 1 <= speed <= 1000:
            raise ValueError("Hand speed must be in the range 1..1000")
        self._raise_for_error(self.arm.robot.rm_set_hand_speed(speed), "rm_set_hand_speed")

    def set_force(self, force: int) -> None:
        if not 1 <= force <= 1000:
            raise ValueError("Hand force must be in the range 1..1000")
        self._raise_for_error(self.arm.robot.rm_set_hand_force(force), "rm_set_hand_force")

    def demo_position_control(self) -> None:
        print("\n=== Demo 1: Position Control through RealMan ===")
        print("Opening all fingers...")
        self.set_positions([0, 0, 0, 0, 0, 0])
        time.sleep(1.0)

        for index, name in enumerate(FINGER_NAMES):
            print(f"Closing {name}...")
            positions = [0] * 6
            positions[index] = 1000
            self.set_positions(positions)
            time.sleep(0.7)

        print("Making fist...")
        self.set_positions([1000, 1000, 1000, 1000, 1000, 1000])
        time.sleep(1.0)
        print("Opening all fingers...")
        self.set_positions([0, 0, 0, 0, 0, 0])
        time.sleep(1.0)

    def demo_speed_force(self) -> None:
        print("\n=== Demo 2: Controller Speed and Force Threshold ===")
        if self.modbus is not None:
            print("[SKIP] This RealMan controller path exposes fast Revo2 position control only.")
            return
        print("Note: RealMan exposes a global force threshold, not BrainCo per-motor current control.")
        self.set_speed(500)
        self.set_force(500)
        print("Closing at speed=500, force threshold=500...")
        self.set_positions([1000, 1000, 1000, 1000, 1000, 1000])
        time.sleep(1.5)
        print("Opening...")
        self.set_positions([0, 0, 0, 0, 0, 0])
        time.sleep(1.5)

    def demo_action_sequence(self) -> None:
        print("\n=== Demo 3: Action Sequence ===")
        actions = [
            ("Fist", [1000, 1000, 1000, 1000, 1000, 1000]),
            ("Open", [0, 0, 0, 0, 0, 0]),
            ("Point", [0, 0, 0, 1000, 1000, 1000]),
            ("OK", [500, 500, 0, 0, 0, 0]),
            ("Open", [0, 0, 0, 0, 0, 0]),
        ]
        for name, positions in actions:
            print(f"Action: {name}")
            self.set_positions(positions)
            time.sleep(0.5)

    def demo_interactive(self) -> None:
        print("\n=== Demo 4: Interactive Control ===")
        print("Commands: o=open, c=close, 1-6=toggle finger, q=quit")
        positions = [0] * 6
        while True:
            try:
                command = input("Command: ").strip().lower()
            except EOFError:
                break
            if command == "q":
                break
            if command == "o":
                positions = [0] * 6
            elif command == "c":
                positions = [1000] * 6
            elif command in {"1", "2", "3", "4", "5", "6"}:
                index = int(command) - 1
                positions[index] = 0 if positions[index] > 500 else 1000
                print(f"{FINGER_NAMES[index]}: {'closed' if positions[index] else 'open'}")
            else:
                print("Unknown command")
                continue
            self.set_positions(positions)

    def run(self, demo_number: int) -> None:
        demos = {
            1: self.demo_position_control,
            2: self.demo_speed_force,
            3: self.demo_action_sequence,
            4: self.demo_interactive,
        }
        if demo_number == 0:
            for number in (1, 2, 3):
                demos[number]()
            return
        try:
            demos[demo_number]()
        except KeyError as exception:
            raise ValueError(f"Unknown demo {demo_number}; choose 0..4") from exception


def configure_tool_port(arm: RealmanControl, controller_generation: str, baudrate: int) -> None:
    """Configure the tool RS485 port when explicitly requested by the user."""
    if controller_generation == "gen4":
        result = arm.robot.rm_set_tool_rs485_mode(1, baudrate)
        operation = "rm_set_tool_rs485_mode(hand mode)"
    else:
        # On generation-3 controllers, port 1 is the tool-interface RS485 port.
        result = arm.robot.rm_set_modbus_mode(1, baudrate, 10)
        operation = "rm_set_modbus_mode(tool RTU master)"
    RealmanHandDemo._raise_for_error(result, operation)


def parse_slave_id(value: str) -> int:
    slave_id = int(value, 0)
    if not 1 <= slave_id <= 254:
        raise argparse.ArgumentTypeError("Revo2 slave ID must be in the range 1..254")
    return slave_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a BrainCo Revo2 hand demo through an RM75 controller",
    )
    parser.add_argument("ip_address", help="RealMan controller IP address")
    parser.add_argument(
        "demo_number",
        nargs="?",
        type=int,
        default=1,
        choices=range(0, 5),
        help="0=run demos 1-3, 1=position, 2=speed/force, 3=actions, 4=interactive",
    )
    parser.add_argument("--port", type=int, default=8080, help="controller API port (default: 8080)")
    parser.add_argument("--timeout", type=int, default=5, help="blocking hand-command timeout in seconds")
    parser.add_argument(
        "--transport",
        choices=("raw-modbus", "realman-hand"),
        default="raw-modbus",
        help="raw-modbus writes BrainCo registers (default); realman-hand uses the generic RM hand API",
    )
    parser.add_argument(
        "--controller-generation",
        choices=("auto", "gen3", "gen4"),
        default="gen3",
        help="RealMan controller generation (default: gen3)",
    )
    parser.add_argument(
        "--slave-id",
        type=parse_slave_id,
        help="Revo2 Modbus ID (default: probe factory IDs 127/right and 126/left)",
    )
    parser.add_argument(
        "--configure-tool-port",
        choices=("gen3", "gen4"),
        help="compatibility alias: select generation and configure the tool port",
    )
    parser.add_argument(
        "--no-configure-tool-port",
        action="store_true",
        help="do not change the current tool RS485 mode or baudrate",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="trigger Revo2 position calibration before the demo",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=460800,
        choices=(115200, 460800),
        help="baud rate supported by both Revo2 Pro and the RM tool port (default: 460800)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"Connecting to RM controller at {args.ip_address}:{args.port}...")
    with RealmanControl(args.ip_address, args.port) as arm:
        print(f"Connected: model={arm.model}, dof={arm.dof}")
        generation = args.configure_tool_port or args.controller_generation
        if args.transport == "raw-modbus":
            initial_slave_id = args.slave_id if args.slave_id is not None else 127
            modbus = Revo2ToolModbus.create(arm, generation, initial_slave_id, args.baudrate)
            modbus.describe()
            if not args.no_configure_tool_port:
                modbus.configure()
            if args.slave_id is None:
                modbus.detect_slave_id()
            else:
                modbus.probe()
            print(
                f"Using raw Revo2 Modbus transport "
                f"({modbus.generation}, slave ID {modbus.slave_id})"
            )
            positions = modbus.read_positions()
            print(f"Revo2 communication OK; current positions: {positions}")
            if args.calibrate:
                modbus.calibrate()
            RealmanHandDemo(arm, timeout=args.timeout, modbus=modbus).run(args.demo_number)
        else:
            if args.configure_tool_port:
                configure_tool_port(arm, args.configure_tool_port, args.baudrate)
                print(f"Configured {args.configure_tool_port} RealMan hand mode at {args.baudrate} baud")
            RealmanHandDemo(arm, timeout=args.timeout).run(args.demo_number)
    print("\n=== Demo completed ===")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nUser interrupted")
        raise SystemExit(130)
    except Exception as exception:
        print(f"ERROR: {exception}", file=sys.stderr)
        raise SystemExit(1)
