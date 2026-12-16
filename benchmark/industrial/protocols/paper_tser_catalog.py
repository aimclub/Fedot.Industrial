"""Published TSER v2 identifiers, member roles and correction metadata."""

from dataclasses import dataclass

from .schema import ProtocolError


ARCHIVE_RECORD = '24195386'
ARCHIVE_NAME = 'TSER Archive Datasets 2024.zip'
ARCHIVE_SIZE = 900293686
ARCHIVE_MD5 = '6e779f855c0b7d736c6cf58a7a4b5b33'
TSML_CATALOG_REVISION = 'bf70850fffa51f47f77ccd8755cfb83107a74c85'

DATASETS = frozenset("""
AcousticContaminationMadrid_nmv AluminiumConcentration AppliancesEnergy AustraliaRainfall
BarCrawl6min BeijingIntAirportPM25Quality BeijingPM10Quality_nmv BeijingPM25Quality_nmv
BenzeneConcentration_nmv BIDMC32HR BIDMC32RR BIDMC32SpO2 BinanceCoinSentiment BitcoinSentiment
BoronConcentration CalciumConcentration CardanoSentiment ChilledWaterPredictor CopperConcentration
Covid19Andalusia Covid3Month DailyOilGasPrices DailyTemperatureLatitude DhakaHourlyAirQuality
ElectricMotorTemperature ElectricityPredictor EthereumSentiment FloodModeling1 FloodModeling2
FloodModeling3 GasSensorArrayAcetone GasSensorArrayEthanol HotwaterPredictor
HouseholdPowerConsumption1_nmv HouseholdPowerConsumption2_nmv IEEEPPG IronConcentration
LiveFuelMoistureContent LPGasMonitoringHomeActivity MadridPM10Quality_nmv MagnesiumConcentration
ManganeseConcentration MethaneMonitoringHomeActivity MetroInterstateTrafficVolume NaturalGasPricesSentiment
NewsHeadlineSentiment NewsTitleSentiment OccupancyDetectionLight ParkingBirmingham_eq PhosphorusConcentration
PotassiumConcentration PPGDalia_eq PrecipitationAndalusia_nmv SierraNevadaMountainsSnow
SodiumConcentration SolarRadiationAndalusia_nmv SteamPredictor SulphurConcentration TetuanEnergyConsumption
VentilatorPressure WaveDataTension WindTurbinePower ZincConcentration
""".split())


@dataclass(frozen=True)
class PublishedMember:
    size: int
    md5: str


@dataclass(frozen=True)
class Correction:
    record: str
    train: PublishedMember
    test: PublishedMember
    dimensions: int | None = None
    series_length: int | None = None


CORRECTIONS = {
    'BenzeneConcentration_nmv': Correction(
        '21871727', PublishedMember(62288050, '466acef2290f4a4c86b27273320981f7'),
        PublishedMember(97256419, 'cbb32547c19094d71860082d619b7891'), dimensions=7, series_length=240,
    ),
    'TetuanEnergyConsumption': Correction(
        '18734328', PublishedMember(1064386, '3405ddfd2337f7fe60a66527411faf8f'),
        PublishedMember(460729, '8a1ae5a11f485ff908fa4b0619be83bb'),
    ),
}


def official_pair(dataset):
    if not isinstance(dataset, str) or dataset not in DATASETS:
        raise ProtocolError(f'{dataset!r} is not in the TSER v2 catalog')
    return f'{dataset}/{dataset}_TRAIN.ts', f'{dataset}/{dataset}_TEST.ts'
