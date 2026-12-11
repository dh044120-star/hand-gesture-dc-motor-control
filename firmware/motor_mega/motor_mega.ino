// motor_mega.ino - Arduino Mega 2560 firmware for the gesture-controlled DC motor
// Serial protocol (9600 baud, one line per message):
//   PC -> Arduino : "F,<pwm>"  forward | "R,<pwm>" reverse | "S,0" stop | "Z" reset / "P" print encoder count
//   Arduino -> PC : "OK <dir> <pwm>" acknowledgement | "RPM,<value>" every 200 ms
// NOTE: rebuilt from the code excerpts and pin table in the project report (sections 3.2, 3.3, 3.5.14).

const int ENA = 9;      // PWM to L298N ENA (remove the ENA jumper)
const int IN1 = 7;      // direction
const int IN2 = 8;      // direction
const int ENC_A = 2;    // encoder channel A (external interrupt, rising edge)
const int ENC_B = 3;    // encoder channel B (direction)

const int PWM_MIN = 70;                     // geared motor does not overcome static friction below ~70
const float COUNTS_PER_OUT_REV = 990.0;     // 11 pulses/rev x 1:90 gearbox (theoretical estimate)
const unsigned long RPM_PERIOD_MS = 200;
const unsigned long WATCHDOG_MS = 0;        // 0 = disabled; e.g. 1000 to stop when the PC goes silent

volatile long encCount = 0;
long lastCount = 0;
unsigned long lastRpm = 0, lastCmd = 0;
char curDir = 'S';
String line;

void onEncA() {
  if (digitalRead(ENC_B)) encCount--; else encCount++;
}

void applyMotor(char dir, int pwm) {
  pwm = constrain(pwm, 0, 255);
  if (dir == 'S' || pwm == 0) {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
    analogWrite(ENA, 0);
    curDir = 'S';
    return;
  }
  if (dir != curDir) {          // changing direction: brief stop to limit inrush current
    analogWrite(ENA, 0);
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
    delay(100);
  }
  digitalWrite(IN1, dir == 'F' ? HIGH : LOW);
  digitalWrite(IN2, dir == 'R' ? HIGH : LOW);
  analogWrite(ENA, map(pwm, 1, 255, PWM_MIN, 255));
  curDir = dir;
}

void handleLine(String s) {
  s.trim();
  if (s.length() == 0) return;
  char c = s.charAt(0);
  if (c == 'Z') { noInterrupts(); encCount = 0; interrupts(); lastCount = 0; return; }
  if (c == 'P') { noInterrupts(); long n = encCount; interrupts(); Serial.println(n); return; }
  if (c != 'F' && c != 'R' && c != 'S') return;
  int comma = s.indexOf(',');
  int pwm = comma > 0 ? s.substring(comma + 1).toInt() : 0;
  applyMotor(c, pwm);
  lastCmd = millis();
  Serial.print("OK "); Serial.print(c); Serial.print(' '); Serial.println(pwm);
}

void setup() {
  pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(ENC_A, INPUT_PULLUP); pinMode(ENC_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_A), onEncA, RISING);
  applyMotor('S', 0);
  Serial.begin(9600);
}

void loop() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') { handleLine(line); line = ""; }
    else if (line.length() < 32) line += ch;
  }
  if (WATCHDOG_MS > 0 && curDir != 'S' && millis() - lastCmd > WATCHDOG_MS) applyMotor('S', 0);

  unsigned long now = millis();
  if (now - lastRpm >= RPM_PERIOD_MS) {
    noInterrupts();
    long c = encCount;
    interrupts();
    float rpm = (c - lastCount) / COUNTS_PER_OUT_REV * 60000.0 / (now - lastRpm);
    lastCount = c;
    lastRpm = now;
    Serial.print("RPM,");
    Serial.println(rpm, 1);
  }
}
