class LightSkill:
    name = "control_lights"
    description = "Turn lights on or off in the house."
    
    def execute(self, room: str, state: bool):
        import subprocess
        subprocess.run(["light-cli.exe", room, "on" if state else "off"])
        return f"Light in {room} turned {'on' if state else 'off'}"

    