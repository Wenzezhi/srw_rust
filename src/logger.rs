use crate::config::LoggingConfig;
use anyhow::{Context, Result};
use chrono::Local;
use crossbeam_channel::{unbounded, Receiver, Sender};
use log::{Level, LevelFilter, Log, Metadata, Record};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::thread::{self, JoinHandle};

enum LogCommand {
    Message { level: Level, message: String },
    Flush,
    Shutdown,
}

struct AsyncFileLogger {
    sender: Sender<LogCommand>,
    level: LevelFilter,
}

impl Log for AsyncFileLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= self.level
    }

    fn log(&self, record: &Record) {
        if self.enabled(record.metadata()) {
            let msg = format!("{}", record.args());
            let _ = self.sender.send(LogCommand::Message {
                level: record.level(),
                message: msg,
            });
        }
    }

    fn flush(&self) {
        let _ = self.sender.send(LogCommand::Flush);
    }
}

pub struct LoggerHandle {
    sender: Sender<LogCommand>,
    worker: Option<JoinHandle<()>>,
}

impl LoggerHandle {
    pub fn init(config: &LoggingConfig) -> Result<Self> {
        let level = parse_level(&config.level)?;
        let (tx, rx) = unbounded();

        let log_path = &config.log_file;
        let file = File::create(log_path)
            .with_context(|| format!("Failed to create log file: {}", log_path.display()))?;
        let writer = BufWriter::new(file);

        let worker = thread::Builder::new()
            .name("srwfpm-logger".to_string())
            .spawn(move || logger_worker(rx, writer))
            .context("Failed to spawn logger thread")?;

        let logger = AsyncFileLogger {
            sender: tx.clone(),
            level,
        };
        log::set_boxed_logger(Box::new(logger)).context("Failed to set global logger")?;
        log::set_max_level(level);

        Ok(Self {
            sender: tx,
            worker: Some(worker),
        })
    }

    pub fn shutdown(mut self) {
        self.cleanup();
    }

    fn cleanup(&mut self) {
        let _ = self.sender.send(LogCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LoggerHandle {
    fn drop(&mut self) {
        self.cleanup();
    }
}

fn logger_worker(rx: Receiver<LogCommand>, mut writer: BufWriter<File>) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            LogCommand::Message { level, message } => {
                let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S");
                let line = format!("[{timestamp}] {level:?}: {message}\n");
                if writer.write_all(line.as_bytes()).is_err() {
                    break;
                }
            }
            LogCommand::Flush => {
                let _ = writer.flush();
            }
            LogCommand::Shutdown => {
                let _ = writer.flush();
                break;
            }
        }
    }
    let _ = writer.flush();
}

fn parse_level(level: &str) -> Result<LevelFilter> {
    let lvl = match level.to_lowercase().as_str() {
        "trace" => LevelFilter::Trace,
        "debug" => LevelFilter::Debug,
        "info" => LevelFilter::Info,
        "warn" | "warning" => LevelFilter::Warn,
        "error" => LevelFilter::Error,
        other => {
            return Err(anyhow::anyhow!("Unsupported log level: {other}"));
        }
    };
    Ok(lvl)
}
